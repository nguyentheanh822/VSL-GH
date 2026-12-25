"""
data/dataset.py
---------------
PyTorch Dataset cho VSL-GH Sign Language Translation.
Doc keypoints .npy + gloss/translation tu dataset.json.
Ho tro data augmentation cho signer-independent training.

v2: skeleton-relative normalization + velocity features (411->822 dim)
"""

import json
import math
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


# ── Constants ────────────────────────────────────────────────────────────────
# Index cac nhom landmark trong vector 411-dim
# Pose:  0:75   (25 landmarks x 3)   -- 25 landmarks
# Face:  75:285 (70 landmarks x 3)   -- 70 landmarks
# LHand: 285:348 (21 landmarks x 3)  -- 21 landmarks
# RHand: 348:411 (21 landmarks x 3)  -- 21 landmarks
POSE_SLICE  = slice(0,   75)
FACE_SLICE  = slice(75,  285)
LHAND_SLICE = slice(285, 348)
RHAND_SLICE = slice(348, 411)

# True MediaPipe shoulder indices inside each view's 25-landmark pose subset:
# - Front view (_F.npy): POSE_ORIG = [0..8, 11, 12, 13, 14, ..., 28] -> shoulders at (9, 10)
# - Side view  (_S.npy): POSE_SCR  = [0..24]                         -> shoulders at (11, 12)
SHOULDER_IDX_BY_VIEW = {
    "F": (9, 10),
    "S": (11, 12),
}
POSE_LR_PAIRS_F = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)]
POSE_LR_PAIRS_S = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)]


# Module-level read-only cache shared across all in-process runs/evals (0 NFS re-reads)
_GLOBAL_KP_CACHE = {}
_GLOBAL_AVAIL_CACHE = {}


class VSLDataset(Dataset):
    """
    Dataset cho VSL-GH SLT.

    Moi sample tra ve:
      keypoints : Tensor (T, 411)  float32
      gloss_ids : Tensor (G,)      long     — gloss token IDs
      trans_ids : Tensor (L,)      long     — translation token IDs (co BOS/EOS)
      gloss_len : int
      trans_len : int
      video_id  : str
    """

    def __init__(
        self,
        base_dir: str,
        split: str,                # "train" | "val" | "test"
        gloss_vocab,               # utils.vocab.Vocab
        trans_vocab,               # utils.vocab.Vocab
        max_seq_len: int = 300,
        max_gloss_len: int = 20,
        max_trans_len: int = 30,
        augment: bool = False,
        aug_flip_prob: float = 0.0,
        aug_speed: tuple = (0.8, 1.2),
        aug_noise_std: float = 0.01,
        aug_rotation_deg: float = 15.0,
        aug_scale: tuple = (0.85, 1.15),
        use_face: bool = True,
        use_velocity: bool = True,
        view_mode: str = "F", # F, S, FS
        dataset_json: str = "data/dataset.json",
        align_frame_gloss_speed: bool = False,
        keypoints_dir: str = "data/keypoints",
        torso_norm_side: bool = True,
    ):
        super().__init__()
        base_dir = Path(base_dir)
        kp_p = Path(keypoints_dir)
        self.kp_dir    = kp_p if kp_p.is_absolute() else (base_dir / kp_p)
        self._kp_key   = str(self.kp_dir)
        self.split     = split
        self.gloss_vocab = gloss_vocab
        self.trans_vocab = trans_vocab
        self.max_seq_len   = max_seq_len
        self.max_gloss_len = max_gloss_len
        self.max_trans_len = max_trans_len
        self.augment   = augment

        # Augmentation params
        self.aug_flip_prob     = aug_flip_prob
        self.aug_speed         = aug_speed
        self.aug_noise_std     = aug_noise_std
        self.aug_rotation_deg  = aug_rotation_deg
        self.aug_scale         = aug_scale
        
        self.use_face          = use_face
        self.use_velocity      = use_velocity
        self.view_mode         = view_mode
        self._kp_cache         = _GLOBAL_KP_CACHE
        self.align_frame_gloss_speed = align_frame_gloss_speed
        self.torso_norm_side   = torso_norm_side

        # Load metadata
        with open(base_dir / dataset_json, encoding="utf-8") as f:
            all_data = json.load(f)

        import os
        from concurrent.futures import ThreadPoolExecutor
        self.samples = [d for d in all_data if d["split"] == split]
        # Cached os.listdir (avoids repeated NFS metadata lookups across runs)
        kp_key = str(self.kp_dir)
        if kp_key not in _GLOBAL_AVAIL_CACHE:
            avail = set(os.listdir(self.kp_dir))
            for sub in ("synthetic_5x",):
                sub_p = self.kp_dir / sub
                if sub_p.is_dir():
                    for fn in os.listdir(sub_p):
                        avail.add(f"{sub}/{fn}")
            _GLOBAL_AVAIL_CACHE[kp_key] = avail
        avail = _GLOBAL_AVAIL_CACHE[kp_key]
        self.samples = [
            d for d in self.samples
            if f"{d['id']}.npy" in avail
        ]
        # Preload ONLY missing keypoints into shared _GLOBAL_KP_CACHE (0 NFS I/O on subsequent runs/epochs)
        missing_ids = []
        seen_ids = set()
        for d in self.samples:
            vid = d["id"]
            if (self._kp_key, vid) not in self._kp_cache and vid not in seen_ids:
                seen_ids.add(vid)
                missing_ids.append(vid)
            if self.view_mode in ["S", "FS"]:
                vid_s = vid.replace("_F", "_S")
                if (self._kp_key, vid_s) not in self._kp_cache and vid_s not in seen_ids and f"{vid_s}.npy" in avail:
                    seen_ids.add(vid_s)
                    missing_ids.append(vid_s)
        if missing_ids:
            def _load_one(vid):
                return vid, np.load(str(self.kp_dir / f"{vid}.npy"))
            with ThreadPoolExecutor(max_workers=16) as ex:
                for vid, arr in ex.map(_load_one, missing_ids):
                    self._kp_cache[(self._kp_key, vid)] = arr
        print(f"[VSLDataset] split={split}: {len(self.samples)} samples (new_loaded={len(missing_ids)}, total_cached={len(self._kp_cache)})", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        entry = self.samples[idx]
        video_id = entry["id"]

        # ── Load keypoints (cached in RAM to avoid NFS latency) ─────────────
        ck = (self._kp_key, video_id)
        if ck not in self._kp_cache:
            self._kp_cache[ck] = np.load(str(self.kp_dir / f"{video_id}.npy"))
        kp_f = self._kp_cache[ck]  # (T, 411)
        
        if self.view_mode in ["S", "FS"]:
            video_id_s = video_id.replace("_F", "_S")
            cks = (self._kp_key, video_id_s)
            if cks not in self._kp_cache:
                s_path = self.kp_dir / f"{video_id_s}.npy"
                self._kp_cache[cks] = np.load(str(s_path)) if s_path.exists() else kp_f.copy()
            kp_s = self._kp_cache[cks]
            
            min_len = min(len(kp_f), len(kp_s))
            kp_f = kp_f[:min_len]
            kp_s = kp_s[:min_len]

        def process_single_view(k, view_tag):
            if not self.use_face:
                k = np.concatenate([k[:, :75], k[:, 285:]], axis=1) # (T, 201)
            return self._normalize_skeleton(k, view=view_tag)

        if self.view_mode == "F":
            kp = process_single_view(kp_f, "F")
        elif self.view_mode == "S":
            kp = process_single_view(kp_s, "S")
        else:
            kf = process_single_view(kp_f, "F")
            ks = process_single_view(kp_s, "S")
            kp = np.concatenate([kf, ks], axis=-1)

        # Truncate to max_seq_len
        T = min(len(kp), self.max_seq_len)
        kp = kp[:T]

        # ── Augmentation (train only) ────────────────────────────────────────
        aug_speed_used = 1.0
        if self.augment and self.split == "train":
            kp, aug_speed_used = self._augment_with_speed(kp)

        # Cap lai T sau augmentation
        T = min(len(kp), self.max_seq_len)
        kp = kp[:T]

        # ── Velocity features (motion dynamics) ──────────────────────────────
        if self.use_velocity:
            kp_vel = np.zeros_like(kp)
            if T > 1:
                kp_vel[1:] = kp[1:] - kp[:-1]
            kp_combined = np.concatenate([kp, kp_vel], axis=-1)
        else:
            kp_combined = kp
            
        kp_tensor = torch.from_numpy(kp_combined).float()

        # ── Gloss IDs ────────────────────────────────────────────────────────
        glosses = [g for g in entry.get("gloss_sequence", []) if g]
        if not glosses and entry.get("gloss_frame_boundaries"):
            glosses = [b["gloss"] for b in entry["gloss_frame_boundaries"] if b.get("gloss")]
        glosses = glosses[:self.max_gloss_len]
        gloss_ids = self.gloss_vocab.encode(glosses)
        gloss_tensor = torch.tensor(gloss_ids, dtype=torch.long)

        # ── Translation IDs ─────────────────────────────────────────────────
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent.parent.parent))
        from source.utils.vocab import tokenize_vi
        trans_tokens = tokenize_vi(entry["translation"])
        trans_tokens = trans_tokens[:self.max_trans_len - 2]  # room for bos/eos
        trans_ids = (
            [self.trans_vocab.bos_idx]
            + self.trans_vocab.encode(trans_tokens)
            + [self.trans_vocab.eos_idx]
        )
        trans_tensor = torch.tensor(trans_ids, dtype=torch.long)

        # ── Frame-level Gloss IDs ──────────────────────────────────────────────
        frame_gloss_ids = torch.full((T,), self.gloss_vocab.blank_idx, dtype=torch.long)
        boundaries = entry.get("gloss_frame_boundaries", [])
        for b in boundaries:
            if self.align_frame_gloss_speed and aug_speed_used != 1.0:
                start_f = min(int(round(b["start"] / aug_speed_used)), T)
                end_f = min(int(round(b["end"] / aug_speed_used)), T)
            else:
                start_f = min(b["start"], T)
                end_f = min(b["end"], T)
            if start_f < end_f:
                g_id = self.gloss_vocab.token2idx.get(b["gloss"], self.gloss_vocab.unk_idx)
                if g_id != self.gloss_vocab.unk_idx:
                    frame_gloss_ids[start_f:end_f] = g_id

        return {
            "keypoints":  kp_tensor,          # (T, 822/411)
            "gloss_ids":  gloss_tensor,        # (G,)
            "frame_gloss_ids": frame_gloss_ids, # (T,)
            "trans_ids":  trans_tensor,        # (L,)
            "gloss_len":  len(gloss_ids),
            "trans_len":  len(trans_ids),
            "seq_len":    T,
            "video_id":   video_id,
        }

    # ── Skeleton normalization ───────────────────────────────────────────────
    def _normalize_skeleton(self, kp: np.ndarray, view: str = "F") -> np.ndarray:
        """
        Skeleton-relative normalization centred at the true anatomical shoulder midpoint:
        1. Translate (x, y) by shoulder midpoint (cx, cy) -> origin (0, 0)
        2. Scale (x, y, z) by Euclidean shoulder width (frontal) or anatomical torso
           height ||mid_hip(23,24) - mid_shoulder(11,12)|| (90-degree lateral when
           torso_norm_side=True, avoiding profile foreshortening collapse)
        3. Undetected landmarks (x == 0 and y == 0) remain strictly 0.0
        """
        kp = kp.copy().astype(np.float32)
        T = len(kp)

        ls_idx, rs_idx = SHOULDER_IDX_BY_VIEW.get(view, (9, 10))
        ls_x, ls_y = kp[:, ls_idx * 3], kp[:, ls_idx * 3 + 1]
        rs_x, rs_y = kp[:, rs_idx * 3], kp[:, rs_idx * 3 + 1]

        cx = ((ls_x + rs_x) / 2.0).reshape(T, 1)
        cy = ((ls_y + rs_y) / 2.0).reshape(T, 1)
        if view == "S" and self.torso_norm_side:
            lh_x, lh_y = kp[:, 23 * 3], kp[:, 23 * 3 + 1]
            rh_x, rh_y = kp[:, 24 * 3], kp[:, 24 * 3 + 1]
            hx = ((lh_x + rh_x) / 2.0).reshape(T, 1)
            hy = ((lh_y + rh_y) / 2.0).reshape(T, 1)
            scale = np.sqrt((hx - cx) ** 2 + (hy - cy) ** 2) + 1e-6
        else:
            scale = (np.sqrt((rs_x - ls_x) ** 2 + (rs_y - ls_y) ** 2) + 1e-6).reshape(T, 1)

        detected = (kp[:, 0::3] != 0.0) | (kp[:, 1::3] != 0.0)
        kp[:, 0::3] = np.where(detected, (kp[:, 0::3] - cx) / scale, 0.0)
        kp[:, 1::3] = np.where(detected, (kp[:, 1::3] - cy) / scale, 0.0)
        kp[:, 2::3] = np.where(detected, kp[:, 2::3] / scale, 0.0)
        return kp

    # ── Augmentation helpers ────────────────────────────────────────────────
    def _augment_with_speed(self, kp: np.ndarray):
        """Apply signer-independent online augmentations on (0,0)-centred keypoints."""
        # 1. Optional horizontal flip (disabled by default: flip_prob=0.0)
        if self.aug_flip_prob > 0.0 and random.random() < self.aug_flip_prob:
            kp = self._horizontal_flip(kp)

        # 2. Temporal speed perturbation
        speed = random.uniform(*self.aug_speed)
        kp = self._temporal_scale(kp, speed)

        # Track detected landmarks so undetected zero-filled joints stay strictly 0.0
        detected = (kp[:, 0::3] != 0.0) | (kp[:, 1::3] != 0.0)

        # 3. Gaussian coordinate noise (applied to detected landmarks only)
        if self.aug_noise_std > 0.0:
            noise = np.random.normal(0.0, self.aug_noise_std, kp.shape).astype(np.float32)
            det3 = np.repeat(detected, 3, axis=1)
            kp = np.where(det3, kp + noise, 0.0)

        # 4. Random 2D rotation around the normalised shoulder midpoint (0.0, 0.0)
        if self.aug_rotation_deg > 0.0:
            deg = random.uniform(-self.aug_rotation_deg, self.aug_rotation_deg)
            kp = self._rotate_xy(kp, deg, detected)

        # 5. Random body scaling around (0.0, 0.0)
        if self.aug_scale is not None:
            scale_factor = random.uniform(self.aug_scale[0], self.aug_scale[1])
            kp[:, 0::3] *= scale_factor
            kp[:, 1::3] *= scale_factor
            kp[:, 2::3] *= scale_factor

        return kp, speed

    def _augment(self, kp: np.ndarray) -> np.ndarray:
        kp, _ = self._augment_with_speed(kp)
        return kp

    def _flip_single_view(self, v: np.ndarray, view: str = "F") -> np.ndarray:
        """Mirror x -> -x around shoulder origin (0,0), swapping L/R pose & hand pairs."""
        v = v.copy()
        det = (v[:, 0::3] != 0.0) | (v[:, 1::3] != 0.0)
        v[:, 0::3] = np.where(det, -v[:, 0::3], 0.0)
        # Swap left/right pose pairs
        pairs = POSE_LR_PAIRS_F if view == "F" else POSE_LR_PAIRS_S
        pose = v[:, POSE_SLICE].reshape(len(v), 25, 3).copy()
        for i, j in pairs:
            tmp = pose[:, i].copy()
            pose[:, i] = pose[:, j]
            pose[:, j] = tmp
        v[:, POSE_SLICE] = pose.reshape(len(v), 75)
        # Swap left/right hand blocks
        if self.use_face:
            l_sl, r_sl = LHAND_SLICE, RHAND_SLICE
        else:
            l_sl, r_sl = slice(75, 138), slice(138, 201)
        lhand = v[:, l_sl].copy()
        rhand = v[:, r_sl].copy()
        v[:, l_sl] = rhand
        v[:, r_sl] = lhand
        return v

    def _horizontal_flip(self, kp: np.ndarray) -> np.ndarray:
        if self.view_mode == "FS":
            half = kp.shape[-1] // 2
            kf = self._flip_single_view(kp[:, :half], view="F")
            ks = self._flip_single_view(kp[:, half:], view="S")
            return np.concatenate([kf, ks], axis=-1)
        return self._flip_single_view(kp, view=self.view_mode)

    def _temporal_scale(self, kp: np.ndarray, speed: float) -> np.ndarray:
        T = len(kp)
        new_T = max(2, int(T / speed))
        indices = np.linspace(0, T - 1, new_T).astype(int)
        return kp[indices]

    def _rotate_xy(self, kp: np.ndarray, deg: float, detected: np.ndarray = None) -> np.ndarray:
        kp = kp.copy()
        rad = math.radians(deg)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        if detected is None:
            detected = (kp[:, 0::3] != 0.0) | (kp[:, 1::3] != 0.0)
        x = kp[:, 0::3]
        y = kp[:, 1::3]
        new_x = x * cos_r - y * sin_r
        new_y = x * sin_r + y * cos_r
        kp[:, 0::3] = np.where(detected, new_x, 0.0)
        kp[:, 1::3] = np.where(detected, new_y, 0.0)
        return kp


def collate_fn(batch):
    """
    Padding batch ve cung chieu dai.
    keypoints: (B, T_max, 411)
    gloss_ids: (B, G_max)
    trans_ids: (B, L_max)
    """
    B = len(batch)
    max_T = max(b["seq_len"]  for b in batch)
    max_G = max(b["gloss_len"] for b in batch)
    max_L = max(b["trans_len"] for b in batch)
    D = batch[0]["keypoints"].shape[-1]  # 411

    keypoints  = torch.zeros(B, max_T, D)
    gloss_ids  = torch.zeros(B, max_G, dtype=torch.long)
    frame_gloss_ids = torch.zeros(B, max_T, dtype=torch.long)
    trans_ids  = torch.zeros(B, max_L, dtype=torch.long)
    kp_mask    = torch.ones(B, max_T,  dtype=torch.bool)   # True = padding
    gloss_mask = torch.ones(B, max_G,  dtype=torch.bool)
    trans_mask = torch.ones(B, max_L,  dtype=torch.bool)

    seq_lens   = torch.zeros(B, dtype=torch.long)
    gloss_lens = torch.zeros(B, dtype=torch.long)
    trans_lens = torch.zeros(B, dtype=torch.long)
    video_ids  = []

    for i, b in enumerate(batch):
        T = b["seq_len"]
        G = b["gloss_len"]
        L = b["trans_len"]

        keypoints[i, :T]  = b["keypoints"]
        gloss_ids[i, :G]  = b["gloss_ids"]
        frame_gloss_ids[i, :T] = b["frame_gloss_ids"]
        trans_ids[i, :L]  = b["trans_ids"]

        kp_mask[i, :T]    = False
        gloss_mask[i, :G] = False
        trans_mask[i, :L] = False

        seq_lens[i]   = T
        gloss_lens[i] = G
        trans_lens[i] = L
        video_ids.append(b["video_id"])

    return {
        "keypoints":   keypoints,    # (B, T, D)
        "kp_mask":     kp_mask,      # (B, T) True=pad
        "gloss_ids":   gloss_ids,    # (B, G)
        "frame_gloss_ids": frame_gloss_ids, # (B, T)
        "gloss_mask":  gloss_mask,   # (B, G)
        "trans_ids":   trans_ids,    # (B, L)
        "trans_mask":  trans_mask,   # (B, L)
        "seq_lens":    seq_lens,     # (B,)
        "gloss_lens":  gloss_lens,   # (B,)
        "trans_lens":  trans_lens,   # (B,)
        "video_ids":   video_ids,
    }
