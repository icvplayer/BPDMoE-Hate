# The Code of This Paper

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
