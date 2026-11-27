<h2>TensorFlow-FlexUNet-Image-Segmentation-Pneumonia-CT (2026/11/27)</h2>
<h3>Pneumonia-CT: AI Generated Pseudo Masks Segmentation Challenge</h3>
Sarah T. Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>Pneumonia-CT </b>
 based on
our <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">TensorFlowFlexUNet Model</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>) and a 512x512-pixel PNG
 ImageMask dataset  
<br><br>
<a href="https://drive.google.com/file/d/1enDzJcJu0sYZbCAULOCg8pBsgLuN033q/view?usp=sharing">
<b>Pneumonia-CT-ImageMask-Dataset.zip
</b>
</a>
which was derived by us from Kaggle:<br><br>
<a href="https://www.kaggle.com/datasets/harshkumarcn005/pneumonia-ct-scan-image-dataset">
Pneumonia CT Scan Image Dataset
</a> by Harsh_ Kumar_cn005 
<br><br>
<hr>
<b>Actual Image Segmentation for Pneumonia-CT Images of 512x512 pixels</b><br>
As shown below, the inferred masks resemble the ground-truth masks except for the first case. <br>
<br>
<table>
<tr>
<th width="320" height="auto">Input: image</th>
<th width="320" height="auto">Mask (ground_truth)</th>
<th width="320" height="auto">Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap010_58.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap010_58.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap010_58.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap018_97.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap018_97.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap018_97.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap034_108.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap034_108.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap034_108.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1. Dataset Citation</h3>
The dataset used here was derived from the following Kaggle:<br><br>
<a href="https://www.kaggle.com/datasets/harshkumarcn005/pneumonia-ct-scan-image-dataset">
Pneumonia CT Scan Image Dataset
</a> by Harsh_ Kumar_cn005 
<br><br>
The following explanation was taken the website above.
<br><br>
<b>About Dataset</b><br>
The Pneumonia CT Scan Image Dataset is a curated collection of chest CT scan images categorized 
into two distinct classes: Pneumonia and Normal. <br>
This dataset is designed to facilitate research and development in the field of medical 
image analysis, particularly in building and evaluating deep learning models for the automated 
detection of pneumonia. Each image is stored in either the PNEUMONIA/ or NORMAL/ directory, 
allowing for straightforward binary classification workflows. The images are high-resolution and provided in .jpg or .png formats, making them compatible with common machine learning libraries and deep learning frameworks. The dataset can be used for tasks such as training convolutional neural networks (CNNs), experimenting with transfer learning using pretrained models like ResNet or VGG, implementing explainable AI techniques such as Grad-CAM for model interpretability, and validating clinical decision support systems. It is particularly valuable for students, researchers, and practitioners working on healthcare AI applications, offering a practical resource for studying disease detection, 
radiological pattern recognition, and image-based diagnostic
<br>
<br>
<b>License</b><br>
Unknown
<br>
<br>
<h3>
2. Pneumonia-CT ImageMask Dataset
</h3>
<h3>2.1 Download ImageMask Dataset</h3>
 If you would like to train this Pneumonia-CT Segmentation model,
 please download our ImageMaskDataset from the Google Drive:  
 <a href="https://drive.google.com/file/d/1enDzJcJu0sYZbCAULOCg8pBsgLuN033q/view?usp=sharing">Pneumonia-CT-ImageMask-Dataset.zip</a>.
Expand the downloaded and put it under the <b>./dataset</b> folder.
<br>
<pre>
./dataset
└─Pneumonia-CT
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
         ├─images
         └─masks
</pre>
<br>
<b>Pneumonia-CT Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Pneumonia-CT/Pneumonia-CT_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images in the training and valid datasets is large enough to use for the
 training set of our segmentation model.
<br>
<br>
<br>
<h3>2.2 Derivation of ImageMask Dataset</h3>
The folder structure of the original train dataset is as follows, but it contains no annotation (mask) files.
<pre>
./Pneumonia Balanced CT
  ├─Normal     ( 2,618 files)
  │   ├─6_Rahimzadeh_normal1_patient146_SR_4_IM00012.png
...
  │   └─16_Morozov_study_0079_25.png
  │	
  └─Pneumonia  ( 2,618 files)
     ├─cap006_7.png
...
     └─cp026_176.png
</pre>
<b>Step 1</b><br>
We generated the first pseudo masks corresponding to the master images in <b>Pneumonia</b> folder
by applying a segmentation (inference) method of the pretrained model 
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-COVID-19-Lesion-CT">
TensorFlow-FlexUNet-Image-Segmentation-COVID-19-Lesion-CT
</a> to the master images.
<br><br>
<b>Step 2</b><br>
We generated our own ImageMask dataset 
<a href="https://drive.google.com/file/d/1enDzJcJu0sYZbCAULOCg8pBsgLuN033q/view?usp=sharing">
Pneumonia-CT-ImageMask-Dataset
</a> 
from all pairs of the first pseudo masks and the master images.
<br><br>
<h3>2.3 Train Sample Images and Masks</h3>
<b>Train_sample_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_sample_masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<h3>
3. Train TensorFlowFlexUNet Model
</h3>
 We trained the Pneumonia-CT TensorFlowFlexUNet model using the following
<a href="./projects/TensorFlowFlexUNet/Pneumonia-CT/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Pneumonia-CT and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
This runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>
<b>Model parameters</b><br>
Defined a small <b>base_filters=16 </b> and large <b>base_kernels=(11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large <b>num_layers=8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
; You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
generator     =  False
image_width    = 512
image_height   = 512
image_channels = 3
num_classes    = 2
base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8
dropout_rate   = 0.05
dilation       = (1,1)
</pre>
<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_focal_dice_loss" and <a href="./src/dice_coef_multiclass.py">"dice_coef_hybrid"</a>.<br>
<pre>
[model]
loss           = "categorical_focal_dice_loss"
metrics        = ["dice_coef_hybrid"]
hybrid_alpha   = 1.6
hybrid_beta    = 0.4
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled the learning_rate_reducer callback and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with the patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b>RGB Color map</b><br>
Specified RGB color map dict for Pneumonia-CT 2 classes.<br>
<pre>
[mask]
mask_datatype= "categorized"
mask_file_format = ".png"
; Pneumonia-CT RGB color map dict for 1+1 classes.
;      Background: black,  Pneumonia: white
rgb_map = {(0,0,0):0,(255,255,255):1,}
</pre>

<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>

By using this callback, on every epoch change, the inference procedure can be called
 for 6 images in the <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> 
<br> 
<!--
As shown below, early in the model training, the predicted masks from our FlexUNet segmentation model showed 
discouraging results.
 However, as training progressed through the epochs, the predictions gradually improved. 
 <br> 
<br>
-->
<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 21,22,23)</b><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/epoch_change_infer_at_middle.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (epoch 43,44,45)</b><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>
In this experiment, the training process was stopped at epoch 45 by EarlyStoppingCallback.<br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/train_console_output_at_epoch45.png" width="1024" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Pneumonia-CT/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/eval/train_metrics.png" width="520" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Pneumonia-CT/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4. Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Pneumonia-CT</b> folder,
and run the following bat file to evaluate the TensorFlowUNet model for Pneumonia-CT.<br>
<pre>
>./2.evaluate.bat
</pre>
This runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer.config
</pre>

Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/evaluate_console_output_at_epoch45.png" width="1024" height="auto">
<br><br>Image-Segmentation-Pneumonia-CT

<a href="./projects/TensorFlowFlexUNet/Pneumonia-CT/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_focal_dice_loss) on this Pneumonia-CT/test was low, and dice_coef_hybrid was high, as shown below.
<br>
<pre>
categorical_focal_dice_loss,0.0132
dice_coef_hybrid,0.9632
</pre>
<br>
<h3>
5. Inference
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Pneumonia-CT</b> folder
and run the following bat file to infer segmentation regions for images using the trained TensorFlowUNet model for Pneumonia-CT.<br>
<pre>
>./3.infer.bat
</pre>
This runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/mini_test_masks.png" width="1024" height="auto"><br>

<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for Pneumonia-CT Images of 512x512 pixels</b><br>
As shown below, the inferred masks look similar to the ground truth masks.<br>
<br>
<table>
<tr>
<th width="320" height="auto">Image</th>
<th width="320" height="auto">Mask (ground_truth)</th>
<th width="320" height="auto">Inferred-mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap011_16.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap011_16.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap011_16.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap012_98.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap012_98.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap012_98.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap017_75.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap017_75.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap017_75.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap018_97.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap018_97.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap018_97.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap020_120.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap020_120.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap020_120.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/images/cap033_93.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test/masks/cap033_93.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Pneumonia-CT/mini_test_output/cap033_93.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. Automated segmentation of COVID-19 lesions in CT scans using attention U-net with hybrid loss functions</b><br>
Samy Bakheet, Rehab Youssef, Mahmoud H. Mofaddel, Moatamad Hassan & Asma Alshehri <br>
<a href="https://www.nature.com/articles/s41598-025-26090-1">
https://www.nature.com/articles/s41598-025-26090-1
</a>
<br><br>
<b>2. Segmentation of COVID-19 Lesions in CT Images</b><br>
Joana Rocha, Sofia Pereira, Aurélio Campilho, Ana Maria Mendonça<br>
<a href="https://ieeexplore.ieee.org/document/9508520">
https://ieeexplore.ieee.org/document/9508520
</a>
<br><br>
<b>3. COVID-19 Lesion Segmentation Using Lung CT Scan Images: Comparative Study Based on Active Contour Models</b><br>
Younes Akbari, Hanadi Hassen, Somaya Al-Maadeed and Susu M. Zughaier <br>
<a href="https://www.mdpi.com/2076-3417/11/17/8039">
https://www.mdpi.com/2076-3417/11/17/8039
</a>
<br><br>
<b>4. Semantic segmentation of COVID-19 lesions with a multiscale dilated convolutional network</b><br>
Jianxiong Zhang, Xuefeng Ding, Dasha Hu & Yuming Jiang <br>
<a href="https://www.nature.com/articles/s41598-022-05527-x?fromPaywallRec=false">
https://www.nature.com/articles/s41598-022-05527-x?fromPaywallRec=false
</a>
<br><br>
<b>5. TensorFlow-FlexUNet-Image-Segmentation-COVID-19-Infection</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-COVID-19-Infection">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-COVID-19-Infection</a>
<br><br>
<b>6. TensorFlow-FlexUNet-Image-Segmentation-COVID-19-Lesion-CT</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-COVID-19-Lesion-CT">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-COVID-19-Lesion-CT</a>
<br><br>
<b>7. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model
</a>
<br><br>
