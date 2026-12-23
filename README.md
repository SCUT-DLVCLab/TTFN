# TTFN and RWTamper

---

Official implementation of TTFN and the RWTamper dataset from the paper "[Bridging the Reality Gap in Tampered Text Detection: A Human-Crafted Real-World Dataset and a Text-Centric Approach](https://ieeexplore.ieee.org/abstract/document/11570917)" (IEEE TIFS 2026).

## 📥 Download

Download [RWTamper from ModelScope](https://www.modelscope.cn/datasets/x5scut/RWTamper). Access is limited to non-commercial research at universities and research institutes.

Applicants must be full-time employees of an eligible institution.

1. Print and hand-sign the [application and legal commitment forms](https://github.com/SCUT-DLVCLab/TTFN/tree/main/application-form). An official departmental seal is accepted.
2. Submit the stamped forms through the SCUT DLVC Lab Dataset Access Portal. [Contact us](mailto:eegtxu@mail.scut.edu.cn) for the link.
3. After approval, the lab will send you the extraction password.

The [model weights](https://www.modelscope.cn/models/x5scut/TTFN-Weight) and [prediction maps](https://www.modelscope.cn/datasets/x5scut/TTFN-Prediction) are available on ModelScope.

## ⚙️ Setup

Use the same Python 3.10 environment for TTFN and PaddleOCR on Linux.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install setuptools==80.9.0 wheel Cython==3.1.2 numpy==1.24.4 opencv-contrib-python==4.10.0.84
python -m pip install --no-build-isolation ./libs/jpegio
python -m pip install --no-cache-dir --no-build-isolation --no-binary=albumentations,qudida -r requirements.txt
```

## 📂 Dataset Structure

Place the datasets you use under `../datasets/` or set `TTFN_DATA_ROOT` to their parent directory.

```text
datasets/
├── RWTamper/
│   ├── train.csv
│   ├── test.csv
│   ├── base/                  # Base
│   ├── osn/                   # OSNs
│   │   ├── imgs/
│   │   ├── masks/
│   │   ├── char_masks/
│   │   └── line_masks/
│   └── post/                  # Post
├── RealTextManipulation/
│   ├── train.txt
│   ├── test.txt
│   ├── JPEGImages/
│   ├── SegmentationClass/
│   ├── char_masks/
│   └── line_masks/
└── DocTamperV1/
    ├── DocTamperV1-TrainingSet/
    │   ├── data.mdb
    │   ├── char_masks/
    │   └── line_masks/
    ├── DocTamperV1-TestingSet/
    ├── DocTamperV1-FCD/
    └── DocTamperV1-SCD/
```

All RWTamper subsets follow the `osn/` layout. All DocTamper splits follow the training set layout.

**Training and inference require both `char_masks/` and `line_masks/`.** Each folder must contain one single-channel PNG per image at its original resolution. If you already have both sets of masks, skip the PaddleOCR step below.

<details>
<summary>Generate missing OCR masks with PaddleOCR</summary>

In the same environment, install GPU PaddlePaddle and run [the OCR script](utils/paddle_ocr.py). This example processes RWTamper-OSNs.

```bash
python -m pip install paddlepaddle-gpu==3.2.0 --index-url https://www.paddlepaddle.org.cn/packages/stable/cu118/
python -m pip install paddleocr==3.3.2 paddlex==3.3.13
python utils/paddle_ocr.py --input-dir ../datasets/RWTamper/osn/imgs \
  --output-dir ../datasets/RWTamper/osn/paddle --device gpu:0
```

Add `--ocr-dir paddle` to the training and inference commands when using these masks.

</details>

## 🚀 Training

Train each RWTamper subset separately with `--subset base`, `osns`, or `post`.

```bash
python main.py train --dataset rwtamper --subset osns --output-dir outputs/osns
python main.py train --dataset rtm --output-dir outputs/rtm
python main.py train --dataset doctamper --output-dir outputs/doctamper
```

For multi-GPU training, set `NPROC_PER_NODE` to the number of GPUs.

```bash
NPROC_PER_NODE=2 ./run.sh train --dataset rwtamper \
  --subset osns --output-dir outputs/osns
```

Training uses the selected test split for validation. Use `best.pth` for inference and `--resume` with `latest.pth` to continue training.

## 🔍 Inference

Place the downloaded [TTFN-Weight](https://www.modelscope.cn/models/x5scut/TTFN-Weight) folder in the repository root. To use your own RWTamper-OSNs checkpoint, pass `--checkpoint outputs/osns/best.pth`.

```bash
python -m inference --dataset rwtamper --subset osns \
  --checkpoint TTFN-Weight/RWTamper-OSNs.pth --save-dir predictions/osns
```

For multi-GPU inference, set `NPROC_PER_NODE` to the number of GPUs.

```bash
NPROC_PER_NODE=2 ./run.sh eval --dataset rwtamper --subset osns \
  --checkpoint TTFN-Weight/RWTamper-OSNs.pth --save-dir predictions/osns
```

To evaluate a Post-trained model on OSNs, keep `--subset osns` and pass the Post checkpoint.

## 📊 Evaluation

```bash
python run_eval.py --dataset rwtamper --subset osns --pred-dir predictions/osns
```

For RTM, use `--dataset rtm`. For DocTamper, use `--dataset doctamper` with `--doc-split testing`, `fcd`, or `scd`.

## 📜 License

The code and dataset are available for non-commercial research under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Original providers retain copyright over their material. Violations of the access terms may result in revocation.

## 📫 Contact

For questions, please contact [eegtxu@mail.scut.edu.cn](mailto:eegtxu@mail.scut.edu.cn).

## ⛔️ Copyright

For commercial inquiries, contact [Prof. Lianwen Jin](mailto:eelwjin@scut.edu.cn).

Copyright © 2025 [DLVC-Lab](https://www.dlvc-lab.net/), South China University of Technology.

## ✒️ Citation

```bibtex
@ARTICLE{11570917,
  author  = {Xu, Guitao and Zhang, Peirong and Jin, Lianwen},
  journal = {IEEE Transactions on Information Forensics and Security},
  title   = {Bridging the Reality Gap in Tampered Text Detection: A Human-Crafted Real-World Dataset and a Text-Centric Approach},
  year    = {2026},
  volume  = {21},
  pages   = {6498--6513}
}
```
