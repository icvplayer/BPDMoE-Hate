# The Code of our paper: Beyond Single-View Detection: A Dual-Space Reasoning Framework for Interpretable Harmful Meme Understanding

### 1 Prepare Data

1 Since the dataset we used involves user privacy, we did not include the data in this code. First, you can find the corresponding papers for the relevant datasets in our thesis. Then, follow the instructions in the papers to download the original data.

2 Use VLM to generate binary viewpoints based on our prompt template and save them in xlsx format. Then it is stored in the corresponding dataset folder within the dataset folder.

### 2 Operating Environment Configuration

```python
pip install -r requirements.txt
```

### 3 Run

Run the following command and set the paths for data and models:

```python
python train_with_lightning_seed.py
```

### 4 Request Data

To obtain the data of the viewpoints we generated, please visit：

https://jsj.top/f/SgJswT

### 5 cite our paper

```note
@inproceedings{DBLP:conf/acl/HouTWZLZGZ26,
  author       = {Wenqing Hou and
                  Hongkui Tu and
                  Ye Wang and
                  Yue Zhang and
                  Yuying Liu and
                  Dong Zhu and
                  Liqun Gao and
                  Bin Zhou},
  title        = {Beyond Single-View Detection: {A} Dual-Space Reasoning Framework for
                  Interpretable Harmful Meme Understanding},
  booktitle    = {{ACL} {(1)}},
  pages        = {10526--10544},
  publisher    = {Association for Computational Linguistics},
  year         = {2026}
}
```
