# VSL-GH Dataset — Non-Commercial Research Data Usage Agreement (DUA)

**Dataset:** VSL-GH (*Vietnamese Sign Language Dataset for General Health Examination*, Ho Chi Minh City variant)  
**Contents:** 8,400 dual-view RGB studio videos (4,200 frontal + 4,200 lateral 90°), image-normalised 2.5D MediaPipe Holistic keypoints (137 landmarks), ELAN (`.eaf`) and JSON temporal gloss annotations, Vietnamese sentence translations, and official signer-independent splits.  
**Data Controller & Author:** Thế Anh Nguyễn (The Saigon International University, Ho Chi Minh City, Vietnam; `theannheleven2o3@gmail.com`)  
**Community Partner:** Centre for Research and Education of the Deaf and Hard of Hearing (CED), Ho Chi Minh City, Vietnam.

---

## Terms and Conditions of Use

By requesting, downloading, or using any part of the **VSL-GH** dataset, the Recipient (individual researcher or authorised academic/research institution) agrees to the following binding terms:

1. **Strictly Non-Commercial Academic Research Use Only.**  
   In accordance with the co-signed written agreement involving CED and all six adult participants (born 1992–2007, all aged ≥ 18 at recording), each providing independent written informed consent in their own right, the VSL-GH dataset (including face-visible RGB videos, derived image-normalised 2.5D keypoints, and annotations) may be used **exclusively for non-commercial scientific, educational, and academic research purposes**. Any commercial use, commercial product integration, paid API/service deployment, or transfer to commercial third parties is strictly prohibited.

2. **Privacy, Dignity, and Prohibition of Re-Identification.**  
   Because facial expressions and mouthing are integral to sign language, raw video recordings contain identifiable human faces. The Recipient **shall not**:
   - Attempt to identify, contact, or link pseudonymised participant IDs (`S01–S06`) to real-world identities;
   - Use any video frames or facial keypoints for biometric recognition, face recognition, deepfake/generative impersonation, or surveillance applications;
   - Publish identifiable video frames or portraits of participants outside strictly scholarly illustration without separate written permission from the Data Controller.

3. **No Redistribution or Sub-Licensing.**  
   The Recipient shall not redistribute, mirror, host publicly, sell, or share copies of the dataset (in whole or in part) with any third party. Any collaborator wishing to use VSL-GH must apply individually through the official controlled-access repository and accept this agreement.

4. **Security and Deletion upon Violation.**  
   The Recipient shall store the dataset on access-controlled institutional or personal research storage and take reasonable technical measures to prevent unauthorised access. Upon breach of this agreement or upon written request by the Data Controller (e.g., if a participant withdraws consent), the Recipient agrees to delete all local copies promptly.

5. **Mandatory Citation.**  
   All publications, theses, presentations, or open-source models trained or evaluated on VSL-GH must cite the VSL-GH paper:
   ```bibtex
   @article{nguyen2026vslgh,
     title   = {VSL-GH: A Sentence-Level Vietnamese Sign Language Dataset for General Health Examination},
     author  = {Nguyen, The Anh},
     year    = {2026},
     url     = {https://github.com/nguyentheanh822/VSL-GH}
   }
   ```

6. **No Warranty.**  
   The dataset is provided *"as is"* for research purposes without warranty of clinical accuracy or fitness for direct medical deployment.

---

**Access Request Checklist (for Zenodo Restricted / Hugging Face Gated):**  
Please provide your full name, institutional affiliation, institutional email address, supervisor/PI name (if student), and a brief 2–3 sentence summary of your non-commercial research purpose when requesting access.
