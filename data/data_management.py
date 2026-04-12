# import random, math, copy
# import cv2

# import torch
# import torch.utils.data as data
# import data.util as util

# import torchvision.transforms.functional as F

# from PIL import Image
# import os
# import openpyxl
# import pandas as pd
# import numpy as np
# import paramiko
# from tqdm import tqdm
# from transformers import BertModel, BertTokenizer
# import clip
# import torchvision
# import torchvision.transforms as transforms
# import torch.nn as nn
# import albumentations as A
# from albumentations.pytorch import ToTensorV2

# class DataManagement(data.Dataset):

#     def __init__(
#         self,
#         root_path="/data/AAAI_dataset",
#         dataset="gossip",
#         image_size=224,
#         is_train=True,
#         duplicate_fake_times=0,
#         use_validset = None,
#         data_augment=False,
#     ):
#         self.duplicate_fake_times = duplicate_fake_times
#         self.data_augment = data_augment
#         self.dataset_name = dataset
#         # assert (
#         #     self.dataset_name == "politi" or self.dataset_name == "gossip"
#         # ), "Error! Only 'gossip' or 'politi' supported!"
#         super(DataManagement, self).__init__()
#         print("duplicate_fake_times: {}".format(self.duplicate_fake_times))
#         print("Dataset: {}".format(self.dataset_name))
#         print("Using More Negative Examples: {}".format(self.data_augment))
#         print("We are resampling bad examples using randint")
#         self.is_train = is_train
#         self.root_path = root_path
#         self.index = 0
#         self.text_max_len = 170
#         # self.token = BertTokenizer.from_pretrained('bert-base-uncased')
#         self.label_dict, self.label_ambiguity = [], []
#         self.image_size = image_size
#         self.resize_and_to_tensor = transforms.Compose(
#             [
#                 transforms.Resize((224, 224)),
#                 transforms.ToTensor(),
#             ]
#         )
#         # dataset_names = ['gossip','politi']
#         # for dataset_name in dataset_names:
#         # wb = openpyxl.load_workbook(root_path+'/{}_{}.xlsx'.format(dataset_name, 'train' if is_train else 'test'))
#         if use_validset == "valid":
#             self.split = use_validset
#         else:
#             self.split = "train" if self.is_train else "test"
#         workbook_name = os.path.join(
#             self.root_path, f"{self.dataset_name}_{self.split}.xlsx")
#         wb = openpyxl.load_workbook(workbook_name)
#         print(f"Workbook name {workbook_name}")
#         sheetnames = wb.sheetnames
#         sheet = wb[sheetnames[0]]
#         rows = sheet.max_row

#         fake_news_num = 0
#         ## calculate true:fake
#         for i in tqdm(range(2, rows + 1)):
#             images_name = str(sheet["C" + str(i)].value)
#             label = int(sheet["D" + str(i)].value)
#             # label = 1 if label == 0 else 0
#             fake_news_num += label

#         thresh = (rows - fake_news_num) / (rows)
#         print(f"non_hate num: {rows-fake_news_num}")
#         print(f"hate num: {fake_news_num}")
#         print(f"thresh: {thresh}")
#         base_ratio = (rows - fake_news_num) / fake_news_num
#         self.pos_weight = torch.tensor(base_ratio)
#         self.thresh = thresh

#         skipped_num = 0
#         for i in tqdm(range(2, rows + 1)):
#             images_name = str(sheet["C" + str(i)].value)
#             label = int(sheet["D" + str(i)].value)
#             # label = 1 if label == 0 else 0
#             content = str(sheet["B" + str(i)].value)
#             category = str(sheet["E" + str(i)].value)

#             hate_content = str(sheet["F" + str(i)].value)
#             non_hate_content = str(sheet["G" + str(i)].value)
#             ##  NEWS TYPE: 0 MULTIMODAL 1 IMAGE 2 TEXT
#             # if not is_use_unimodal or "multi" in category:
#             #     category = 0
#             # elif "image" in category:
#             #     category = 1
#             # else:
#             #     category = 2
#             # imgs = images_name.split('|')
#             record = {}
#             record["images"] = images_name
#             record["label"] = label
#             record["content"] = content
#             record["hate_content"] = hate_content
#             record["non_hate_content"] = non_hate_content
#             # record["subfolder"] = "{}_{}".format(
#             #     self.dataset_name, "train" if is_train else "test"
#             # )

#             record["subfolder"] = f"{self.dataset_name}_{self.split}"

#             record["category"] = category
#             self.label_dict.append(record)
#             if label == 1 and self.is_train:
#                 for times in range(self.duplicate_fake_times):
#                     self.label_dict.append(record)
#         print(f"Skipped Num {skipped_num}")
#         self.not_valid_set = set()

#         assert len(self.label_dict) != 0, "Error: GT path is empty."

 
#         # if self.data_augment and self.is_train:
#         #     self.transform = A.Compose([
#         #         A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.1),
#         #         A.RGBShift(r_shift_limit=5, g_shift_limit=5, b_shift_limit=5, p=0.1),
#         #         A.Resize(224, 224),
#         #     ])
#         # else:
#         #     self.transform = A.Compose([
#         #         A.Resize(224, 224),
#         #         # 无翻转、无颜色扰动、无归一化
#         #     ])

#         self.fixed_augment_samples = []
#         if self.data_augment and self.is_train:
#             # 1. 计算需要扩增多少条
#             raw_len = len(self.label_dict)
#             target_len = int(round(raw_len * 1.2))
#             add_len = target_len - raw_len
#             print(f"[Fixed Aug] raw={raw_len}, target={target_len}, add={add_len}")

#             # 2. 构造固定的随机变换（只用几何/颜色，不用随机裁剪）
#             fixed_aug = A.Compose([
#                 A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
#                 A.RGBShift(r_shift_limit=5, g_shift_limit=5, b_shift_limit=5, p=0.5),
#                 A.OneOf([
#                     A.Sharpen(alpha=(0.1, 0.2), lightness=(0.5, 1.0), p=0.3),
#                     A.Blur(blur_limit=3, p=0.2),
#                 ], p=0.4),
#             # 超像素/像素化（轻量）
#             A.PixelDropout(dropout_prob=0.02, p=0.1),

#                 A.Resize(224, 224),
#             ])

#             # 3. 随机选 add_len 条，用固定种子做增强
#             rng = random.Random(42)          # 固定种子
#             aug_indices = rng.choices(range(raw_len), k=add_len)
#             for idx in aug_indices:
#                 rec = copy.deepcopy(self.label_dict[idx])
#                 img_path = os.path.join(
#                     self.root_path, "Images",
#                     f"{self.dataset_name}_{self.split}", rec["images"]
#                 )
#                 image = np.array(Image.open(img_path).convert("RGB"))
#                 image = fixed_aug(image=image)["image"]
#                 rec["_aug_image"] = image    # 用字段保存增强后的图
#                 self.fixed_augment_samples.append(rec)

#         # 最终数据集 = 原始 + 固定增强
#         self.all_items = self.label_dict + self.fixed_augment_samples
#         print(f"Final train samples: {len(self.all_items)}")

#         # ---------- 测试/验证集不做任何增强 ----------
#         if not (self.data_augment and self.is_train):
#             self.all_items = self.label_dict

#         # 统一把 resize 做成无随机性的
#         self.base_transform = A.Compose([A.Resize(224, 224)])

#     # def __getitem__(self, index):
#         # while True:
#         #     record = self.label_dict[index]
#         #     images, label, content, hate_content, non_hate_content = \
#         #         record["images"], record["label"], record["content"], \
#         #         record["hate_content"], record["non_hate_content"]

#         #     GT_path = os.path.join(
#         #         self.root_path, "Images",
#         #         f"{self.dataset_name}_{self.split}", images
#         #     )
#         #     try:
#         #         image = Image.open(GT_path).convert('RGB')
#         #         image = np.array(image)          # albumentations 需要 numpy
#         #         break
#         #     except Exception as e:
#         #         print(f"[Warning] load failed {GT_path}, resample")
#         #         index = random.randint(0, len(self.label_dict) - 1)

#         # # ---------- 文本增强（三条一起走） ----------
#         # def augment_text(text):
#         #     if not (self.data_augment and self.is_train):
#         #         return text
#         #     tokens = text.split()
#         #     tokens = [t for t in tokens if random.random() > 0.1]          # random drop
#         #     if len(tokens) > 1:
#         #         i, j = random.sample(range(len(tokens)), 2)                # random swap
#         #         tokens[i], tokens[j] = tokens[j], tokens[i]
#         #     return ' '.join(tokens)

#         # # content          = augment_text(content)
#         # # hate_content     = augment_text(hate_content)
#         # # non_hate_content = augment_text(non_hate_content)

#         # # ---------- 图像增强 ----------
#         # image = self.transform(image=image)['image']   # tensor C×H×W
#         # image = Image.fromarray(image)       # PIL，给 processor

#         # return (content, image, image, label, 0,
#         #         hate_content, non_hate_content), (GT_path)

#     # def __len__(self):
#     #     return len(self.label_dict)

#     def __getitem__(self, index):
#         # 不再 while True，因为已经离线增强，几乎不会报错
#         record = self.all_items[index]

#         images, label, content, hate_content, non_hate_content = \
#             record["images"], record["label"], record["content"], \
#             record["hate_content"], record["non_hate_content"]

#         # 优先用离线增强好的图
#         if "_aug_image" in record:
#             image = record["_aug_image"]
#         else:
#             GT_path = os.path.join(
#                 self.root_path, "Images",
#                 f"{self.dataset_name}_{self.split}", images
#             )
#             image = np.array(Image.open(GT_path).convert("RGB"))

#         # 统一 resize
#         image = self.base_transform(image=image)["image"]
#         image = Image.fromarray(image)

#         # …… 后续文本、返回格式等保持原样 ……
#         return (content, image, image, label, 0,
#                 hate_content, non_hate_content), \
#                (os.path.join(self.root_path, "Images",
#                            f"{self.dataset_name}_{self.split}", images))

#     def __len__(self):
#         return len(self.all_items)

#     def to_tensor(self, img):
#         img = Image.fromarray(img)
#         img_t = F.to_tensor(img).float()
#         return img_t



import random

import cv2

import torch
import torch.utils.data as data
import data.util as util

import torchvision.transforms.functional as F

from PIL import Image
import os
import openpyxl
import pandas as pd
import numpy as np
import paramiko
from tqdm import tqdm
from transformers import BertModel, BertTokenizer
import clip
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn


class DataManagement(data.Dataset):

    def __init__(
        self,
        root_path="/data/AAAI_dataset",
        dataset="gossip",
        image_size=224,
        is_train=True,
        data_augment=False,
        duplicate_fake_times=0,
        use_validset = None,
    ):
        self.duplicate_fake_times = duplicate_fake_times
        self.data_augment = data_augment
        self.dataset_name = dataset
        # assert (
        #     self.dataset_name == "politi" or self.dataset_name == "gossip"
        # ), "Error! Only 'gossip' or 'politi' supported!"
        super(DataManagement, self).__init__()
        print("duplicate_fake_times: {}".format(self.duplicate_fake_times))
        print("Dataset: {}".format(self.dataset_name))
        print("Using More Negative Examples: {}".format(self.data_augment))
        print("We are resampling bad examples using randint")
        self.is_train = is_train
        self.root_path = root_path
        self.index = 0
        self.text_max_len = 170
        # self.token = BertTokenizer.from_pretrained('bert-base-uncased')
        self.label_dict, self.label_ambiguity = [], []
        self.image_size = image_size
        self.resize_and_to_tensor = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )
        # dataset_names = ['gossip','politi']
        # for dataset_name in dataset_names:
        # wb = openpyxl.load_workbook(root_path+'/{}_{}.xlsx'.format(dataset_name, 'train' if is_train else 'test'))
        if use_validset == "valid":
            self.split = use_validset
        else:
            self.split = "train" if self.is_train else "test"
        workbook_name = os.path.join(
            self.root_path, f"{self.dataset_name}_{self.split}.xlsx")
        wb = openpyxl.load_workbook(workbook_name)
        print(f"Workbook name {workbook_name}")
        sheetnames = wb.sheetnames
        sheet = wb[sheetnames[0]]
        rows = sheet.max_row

        fake_news_num = 0
        ## calculate true:fake
        for i in tqdm(range(2, rows + 1)):
            images_name = str(sheet["C" + str(i)].value)
            label = int(sheet["D" + str(i)].value)
            # label = 1 if label == 0 else 0
            fake_news_num += label

        thresh = (rows - fake_news_num) / (rows)
        print(f"non_hate num: {rows-fake_news_num}")
        print(f"hate num: {fake_news_num}")
        print(f"thresh: {thresh}")
        base_ratio = (rows - fake_news_num) / fake_news_num
        self.pos_weight = torch.tensor(base_ratio)
        self.thresh = thresh

        skipped_num = 0
        for i in tqdm(range(2, rows + 1)):
            images_name = str(sheet["C" + str(i)].value)
            label = int(sheet["D" + str(i)].value)
            # label = 1 if label == 0 else 0
            content = str(sheet["B" + str(i)].value)
            category = str(sheet["E" + str(i)].value)

            hate_content = str(sheet["F" + str(i)].value)
            non_hate_content = str(sheet["G" + str(i)].value)
            ##  NEWS TYPE: 0 MULTIMODAL 1 IMAGE 2 TEXT
            # if not is_use_unimodal or "multi" in category:
            #     category = 0
            # elif "image" in category:
            #     category = 1
            # else:
            #     category = 2
            # imgs = images_name.split('|')
            record = {}
            record["images"] = images_name
            record["label"] = label
            record["content"] = content
            record["hate_content"] = hate_content
            record["non_hate_content"] = non_hate_content
            # record["subfolder"] = "{}_{}".format(
            #     self.dataset_name, "train" if is_train else "test"
            # )

            record["subfolder"] = f"{self.dataset_name}_{self.split}"

            record["category"] = category
            self.label_dict.append(record)
            if label == 1 and self.is_train:
                for times in range(self.duplicate_fake_times):
                    self.label_dict.append(record)
        print(f"Skipped Num {skipped_num}")
        self.not_valid_set = set()

        assert len(self.label_dict) != 0, "Error: GT path is empty."

        self.transform = transforms.Compose([
        transforms.Resize((224, 224)),  # 中心裁剪为 224×224
        transforms.ToTensor(),
        ])

    def __getitem__(self, index):  # dataloader随机抽取的样本序号

        GT_size = self.image_size  # 这个自己指定一下  # 224
        find_path = False
        # get GT image
        while not find_path:
            record = self.label_dict[index]
            images, label, content, hate_content, non_hate_content = (
                record["images"],
                record["label"],
                record["content"],
                record["hate_content"],
                record["non_hate_content"],
            )

            GT_path = images  # imgs[np.random.randint(0,len(imgs))]
            img_GT = None
            # try:
            GT_path = "{}/{}/{}/{}".format(
                self.root_path, "Images", f"{self.dataset_name}_{self.split}", GT_path
            )

            if not GT_path in self.not_valid_set:

                img_GT = cv2.imread(GT_path, cv2.IMREAD_COLOR)  # util.read_img(GT_path)
                if img_GT is None:
                    img_GT = Image.open(GT_path)
                    img_GT = self.resize_and_to_tensor(img_GT).float()
                    if img_GT.shape[0] == 1:
                        img_GT = img_GT.expand(3, -1, -1)
                    elif img_GT.shape[0] == 4:
                        img_GT = img_GT[:3, :, :]
                else:
                    img_GT = img_GT.astype(np.float32) / 255.0
                    if img_GT.ndim == 2:
                        img_GT = np.expand_dims(img_GT, axis=2)
                    # some images have 4 channels
                    if img_GT.shape[2] > 3:
                        img_GT = img_GT[:, :, :3]

                    img_GT = util.channel_convert(img_GT.shape[2], "RGB", [img_GT])[0]
                    H_origin, W_origin, _ = img_GT.shape  # 800*721

                    ###### directly resize instead of crop
                    img_GT = cv2.resize(
                        np.copy(img_GT),
                        (GT_size, GT_size),
                        interpolation=cv2.INTER_LINEAR,
                    )  # 线性插值缩放

                    orig_height, orig_width, _ = img_GT.shape
                    H, W, _ = img_GT.shape

                    # BGR to RGB, HWC to CHW, numpy to tensor
                    if img_GT.shape[2] == 3:
                        img_GT = img_GT[:, :, [2, 1, 0]]

                    img_GT = torch.from_numpy(
                        np.ascontiguousarray(np.transpose(img_GT, (2, 0, 1)))
                    ).float()  # 转化成channel*height*width

                    if (
                        H_origin < 100
                        or W_origin < 100
                        or H_origin / W_origin < 0.33
                        or H_origin / W_origin > 3
                    ):  #'text' in category:
                        # print(f"Unimodal text detected {H_origin} {W_origin}. Set as zero matrix")
                        find_path = False
                        # self.not_valid_set.add(GT_path)
                        # img_GT = torch.zeros_like(img_GT)
                    elif len(content) < 4 or len(hate_content) < 4 or len(non_hate_content) < 4:  #'image' in category:
                        # print("Unimodal image detected. Set as \"No image provided for this news\"")
                        # content = "No image provided for this news"
                        find_path = False
                        self.not_valid_set.add(GT_path)
                    else:
                        find_path = True

            index = np.random.randint(0, len(self.label_dict))

            # except Exception:
            #     print("[Exception] load image error at {}. Using a zero-matrix instead")
            #     img_GT = torch.zeros((3, GT_size, GT_size))
        for idx, img in enumerate(img_GT):
            if torch.all(img == 0):
                print(f"[Warning] Image {GT_path[idx]} is all zeros!")
        # AMBIGUITY: SAME, REPEATED CODE
        return (content, img_GT, img_GT, label, 0, hate_content, non_hate_content), (GT_path)

    def __len__(self):
        return len(self.label_dict)

    def to_tensor(self, img):
        img = Image.fromarray(img)
        img_t = F.to_tensor(img).float()
        return img_t
