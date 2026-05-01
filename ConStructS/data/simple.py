import torch
import torchvision
from PIL import Image
import glob
import matplotlib.pyplot as plt
import numpy as np
import torchvision.transforms as transforms

#main_pth = "/mnt/ceph/tco/TCO-Staff/Homes/venkateda/pytorch-CycleGAN-and-pix2pix/datasets/organs/trainB/"
#main_path = "/media/data_hdd/datasets/venkateda/testB/"
#main_path = "/mnt/ceph/tco/TCO-Staff/Homes/venkateda/contrastive-unpaired-translation/results/org_cut/test_latest/images/fake_B/"
main_path = "/mnt/ceph/tco/TCO-Staff/Homes/venkateda/semantically-robust-translation/contrastive-unpaired-translation/trainA_label/"
#img = Image.open(main_path+"0_0_img00000.png").convert('RGB')

label1 = np.array(Image.open(main_path + "3500_lbl01500.png").convert('RGB'))
label2 = Image.open(main_path + "3500_lbl01500.png").convert('RGB')

r_size = transforms.Resize([256,256], Image.BICUBIC)
#c_label1  = torch.from_numpy(label1).transpose(2,0,1)
#print(c_label1.shape)

label2 = transforms.ToTensor()(label2).unsqueeze(0)


print(np.unique(label1), label1.shape)
print(torch.unique(label2), label2.shape)
#print(torch.unique(c_label1), c_label1.shape)

plt.imshow(label1, cmap='magma')
plt.show()
"""file_name = [files for files in glob.glob(main_path+"*.png")]
print(file_name[0].split('/')[-1])

for i, files in enumerate(file_name):
    path_name = main_path + files.split('/')[-1]
    img = np.array(Image.open(path_name).convert('RGB'))
    if i<=4:
        fig = plt.figure()
        plt.imshow(img)
        fig.savefig(f"{i}_{files.split('/')[-1]}.png")
    else:
        break




#img = Image.open(main_pth+"7800_frame0850.png").convert('RGB')
#print(img.size, img.width, img.height)


#cropped_img = torchvision.transforms.RandomCrop((452, 256))(img)
#print(cropped_img.size)"""

