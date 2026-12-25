import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TemporalBlock(nn.Module):
    """Non-causal (symmetric) dilated residual TCN block with Pre-LayerNorm & GELU.

    Matches the bidirectional offline context and LayerNorm stability used by
    Conformer and Mamba encoders while retaining pure dilated 1D convolution.
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, dilation, dropout=0.1):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.norm1 = nn.LayerNorm(n_inputs)
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, padding=pad, dilation=dilation)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(n_outputs)
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, padding=pad, dilation=dilation)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None

    def forward(self, x):
        # x: (B, C, T)
        h = self.norm1(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop1(self.act1(self.conv1(h)))
        h = self.norm2(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop2(self.act2(self.conv2(h)))
        res = x if self.downsample is None else self.downsample(x)
        return h + res


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.1):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(num_channels):
            in_ch = num_inputs if i == 0 else num_channels[i - 1]
            dilation = 2 ** i
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dilation=dilation, dropout=dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class TCNSLTModel(nn.Module):
    def __init__(self, vocab_size, num_encoder_layers=6, num_decoder_layers=6, d_model=512, nhead=8,
                 dim_feedforward=2048, dropout=0.1, input_dim=822, max_seq_len=300, gloss_vocab_size=None):
        super().__init__()
        _gloss_size = gloss_vocab_size if gloss_vocab_size is not None else vocab_size

        self.is_multi_view = (input_dim == 1644)
        proj_in = 822 if self.is_multi_view else input_dim
        self.input_proj = nn.Sequential(
            nn.Linear(proj_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        if self.is_multi_view:
            self.fusion_proj = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        num_channels = [d_model] * num_encoder_layers
        self.encoder = TemporalConvNet(d_model, num_channels, kernel_size=3, dropout=dropout)
        self.norm_f = nn.LayerNorm(d_model)

        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)

        self.output_proj = nn.Linear(d_model, vocab_size)
        self.gloss_proj = nn.Linear(d_model, _gloss_size)

        self.tgt_emb = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=max_seq_len)

    def generate_square_subsequent_mask(self, sz: int):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0))
        return mask

    def _encode(self, src, src_mask=None):
        if self.is_multi_view:
            src_f = torch.cat([src[:, :, :411], src[:, :, 822:1233]], dim=-1)
            src_s = torch.cat([src[:, :, 411:822], src[:, :, 1233:1644]], dim=-1)
            src_emb = self.fusion_proj(torch.cat([self.input_proj(src_f), self.input_proj(src_s)], dim=-1))
        else:
            src_emb = self.input_proj(src)
        if src_mask is not None:
            src_emb = src_emb.masked_fill(src_mask.unsqueeze(-1), 0.0)
        memory = self.encoder(src_emb.permute(0, 2, 1)).permute(0, 2, 1)
        memory = self.norm_f(memory)
        return memory

    def forward(self, src, src_mask, tgt, tgt_mask=None):
        memory = self._encode(src, src_mask)
        gloss_logits = self.gloss_proj(memory)

        tgt_emb = self.pos_encoder(self.tgt_emb(tgt))
        tgt_causal_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)

        outs = self.decoder(
            tgt_emb, memory,
            tgt_mask=tgt_causal_mask,
            memory_mask=None,
            tgt_key_padding_mask=tgt_mask,
            memory_key_padding_mask=src_mask,
        )
        translation_logits = self.output_proj(outs)
        ctc_log_probs = torch.nn.functional.log_softmax(gloss_logits, dim=-1).permute(1, 0, 2).float()
        return translation_logits, ctc_log_probs

    @torch.no_grad()
    def greedy_decode(self, src, src_mask, bos_idx, eos_idx, max_len=50):
        memory = self._encode(src, src_mask)
        B = src.size(0)
        ys = torch.full((B, 1), bos_idx, dtype=torch.long, device=src.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            tgt_emb = self.pos_encoder(self.tgt_emb(ys))
            tgt_causal_mask = self.generate_square_subsequent_mask(ys.size(1)).to(ys.device)
            outs = self.decoder(
                tgt_emb, memory,
                tgt_mask=tgt_causal_mask,
                memory_mask=None,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=src_mask,
            )
            next_token = self.output_proj(outs[:, -1]).argmax(-1)
            next_token = torch.where(finished, torch.full_like(next_token, eos_idx), next_token)
            ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == eos_idx)
            if finished.all():
                break
        return ys[:, 1:]

    @torch.no_grad()
    def beam_search_decode(self, src, src_mask, bos_idx, eos_idx, beam_size=4, max_len=50, length_penalty=0.6):
        memory = self._encode(src, src_mask)
        B = src.size(0)
        device = src.device
        results = []
        for b in range(B):
            mem_b = memory[b:b+1]
            mask_b = src_mask[b:b+1] if src_mask is not None else None
            beams = [(0.0, [bos_idx])]
            completed = []
            for _ in range(max_len):
                candidates = []
                active = []
                for score, seq in beams:
                    if seq[-1] == eos_idx:
                        completed.append((score, seq))
                    else:
                        active.append((score, seq))
                if not active:
                    break
                cur_seqs = torch.tensor([seq for _, seq in active], dtype=torch.long, device=device)
                n_act = cur_seqs.size(0)
                mem_rep = mem_b.expand(n_act, -1, -1)
                mask_rep = mask_b.expand(n_act, -1) if mask_b is not None else None
                tgt_emb = self.pos_encoder(self.tgt_emb(cur_seqs))
                tgt_causal_mask = self.generate_square_subsequent_mask(cur_seqs.size(1)).to(device)
                outs = self.decoder(
                    tgt_emb, mem_rep,
                    tgt_mask=tgt_causal_mask,
                    memory_mask=None,
                    tgt_key_padding_mask=None,
                    memory_key_padding_mask=mask_rep,
                )
                log_probs = torch.nn.functional.log_softmax(self.output_proj(outs[:, -1]), dim=-1)
                topk_lp, topk_idx = log_probs.topk(beam_size, dim=-1)
                for i, (score, seq) in enumerate(active):
                    for k in range(beam_size):
                        tok = int(topk_idx[i, k].item())
                        candidates.append((score + float(topk_lp[i, k].item()), seq + [tok]))
                candidates.sort(key=lambda x: x[0] / (((5 + len(x[1])) / 6) ** length_penalty), reverse=True)
                beams = candidates[:beam_size]
            all_hyps = completed + beams
            all_hyps.sort(key=lambda x: x[0] / (((5 + len(x[1])) / 6) ** length_penalty), reverse=True)
            best_seq = all_hyps[0][1][1:]
            results.append(best_seq)
        max_out = max((len(r) for r in results), default=1)
        out = torch.full((B, max_out), eos_idx, dtype=torch.long, device=device)
        for b, r in enumerate(results):
            if r:
                out[b, :len(r)] = torch.tensor(r, dtype=torch.long, device=device)
        return out
