from __future__ import print_function, division
from cProfile import label
import os
import h5py
import torch
import torch.utils.data
import torchvision
from skimage import io
from torch.utils.data import Dataset
import random
import numpy as np
from torch.utils.data.sampler import SubsetRandomSampler


class Images_Dataset(Dataset):
    """Class for getting data as a Dict
    Args:
        images_dir = path of input images
        labels_dir = path of labeled images
        transformI = Input Images transformation (default: None)
        transformM = Input Labels transformation (default: None)
    Output:
        sample : Dict of images and labels"""

    def __init__(self, images_dir, labels_dir):

        self.images = sorted(os.listdir(images_dir))
        self.labels = sorted(os.listdir(labels_dir))
        self.images_dir = images_dir
        self.labels_dir = labels_dir

    def __len__(self):
        return len(self.images_dir)

    def __getitem__(self, idx):

        for i in range(len(self.images_dir)):
            img_h5 = h5py.File(self.images_dir[i], 'r')
            label_h5 = h5py.File(self.labels_dir[i], 'r')

            image = np.array(img_h5['i1']).transpose(2,0,1)
            label = np.array(label_h5['mask']).reshape(-1, 128, 128)
            # if self.transformI:
            #     image = self.transformI(image)
            # if self.transformM:
            #     label = self.transformM(label)
            sample = {'images': image, 'labels': label}

        return sample


class Images_Dataset_folder(torch.utils.data.Dataset):
    """Class for getting individual transformations and data
    Args:
        images_dir = path of input images
        labels_dir = path of labeled images
    Output:
        img = c,h,w
        label = c,h,w"""

    def __init__(self, images_dir, labels_dir):
        self.images = sorted(os.listdir(images_dir))
        self.labels = sorted(os.listdir(labels_dir))
        self.images_dir = images_dir
        self.labels_dir = labels_dir


    def __len__(self):

        return len(self.images)


    def __getitem__(self, i):
        img_h5 = h5py.File(self.images_dir + self.images[i], 'r')
        label_h5 = h5py.File(self.labels_dir + self.labels[i], 'r')

        img1 = np.array(img_h5['img']).transpose(2, 0, 1)
        label1 = np.array(label_h5['mask']).reshape(-1, 128, 128)

        img = torch.from_numpy(img1)
        label = torch.from_numpy(label1)

        return img, label
    
if __name__ == "__main__":
    dataset = Images_Dataset_folder('Z:\dataset\landslide\TrainData\img\\', 'Z:\dataset\landslide\TrainData\mask\\')
    # num_train = len(dataset) 
    # indices = list(range(num_train))
    # # split = int(np.floor(valid_size * num_train))

    # # if shuffle:
    # #     np.random.seed(random_seed)
    # #     np.random.shuffle(indices)    
    # sampler = SubsetRandomSampler(dataset)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=32, num_workers=2)
    for x,y in train_loader:
        print(x.shape), print(y.shape)
        break
    print(torch.unique(y))