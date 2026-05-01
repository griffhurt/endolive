# ConStructS


## Description
In this project we intend to generate fully labelled surgical datasets from simulated images. GAN based approach was explored to translate simulated images to realistic surgical images by simultaneously maintaining semantic consistency and realism. Checkout the paper [here](https://arxiv.org/abs/2309.03048)

Follow the below stated procedure to install the dependencies and run the model

## Installation
Create a python virtual environment. This project was developed with python version 3.8 
```
python -m venv <env_name>
```
Activate the environment to install the dependecies
```
source <env_name>/bin/activate
pip install -r requirements.txt
```
## Usage

### Datasets

1. The laparoscopic synthetic datasets from the LapMUNIIT model can be downloaded from [here](http://opencas.dkfz.de/image2image/). A total of 20,000 input images were used.
2. For the gastrectomy dataset, download both the real and synthetic datasets from [here](https://www.kaggle.com/datasets/yjh4374/sisvse-dataset).
3. The real Cholec80 images can be downloaded from [here](http://camma.u-strasbg.fr/datasets).
4. Download the CholecSeg8K dataset from [here](https://www.kaggle.com/datasets/newslab/cholecseg8k/code).

### Run the code

#### Create the data folders
Create the data splits as mentioned in the paper and place them in the respective folders (trainA, trainB, testA, testB). See this [file](https://gitlab.com/nct_tso_public/constructs/-/blob/main/data/unaligned_dataset.py?ref_type=heads) for the data format.

#### Set the parameters
The folder `options` contains files on all the parameters needed to run the model.

#### Run the scripts

```
python3 train.py --dataroot <path_to_the_dataset> --name <exp_name> --CUT_mode CUT --load_size 512 --crop_hsize 256 --crop_wsize 512 --semantic True --lambda_semantic 5.0 --save_epoch_freq 1 --n_epochs 25
```

- A folder `checkpoints` is created and the model checkpoints are saved for every epoch under the `<exp_name>`. Change the saving frequency by using the option `save_epoch_freq`.
- Under the `<exp_name>` folder, the loss values of the models are logged to a `loss_log.txt` file and the images generated are stored in the `web` folder.

#### Test run
```
python3 test.py --dataroot <path_to_the_dataset> --checkpoints_dir <path_to_chkpt_dir> --name <exp_name> --CUT_mode CUT --load_size 512 --crop_hsize 256 --crop_wsize 512 --num_test <num_test_images_to_gen> --test True --test_label 25 --epoch <which_epoch>
```
- A folder `results` is created with the `<exp_name>` and all the genrated test images are stored here.
