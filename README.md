# Welding Defect Detection Using Image Processing

A Digital Image Processing course project at Gebze Technical University, developed by Sultan Azize Kuru and Dilara.

## Objective

This project aims to locate welding defects in images using classical image processing with Python and OpenCV. The main research question is whether contrast enhancement and morphological operations improve defect localization compared with Otsu thresholding alone.

## Dataset

The project uses [The Welding Defect Dataset v2](https://huggingface.co/datasets/avinashhm/the-welding-defect-dataset-v2/tree/main). It contains 2,028 images with matching annotation files across three splits.

| Split | Images |
| --- | ---: |
| `train` | 1,619 |
| `valid` | 283 |
| `test` | 126 |

The dataset includes `Bad Weld`, `Good Weld`, and `Defect` annotations. The localization experiment focuses on the `Defect` class. Its reference boxes are used to evaluate the boxes produced independently by the image processing pipeline.

### Download on Windows

Run the following commands in PowerShell. The dataset will be saved in `Downloads\welding-defect-dataset-v2`, outside the repository.

```powershell
py -m pip install huggingface_hub
py -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='avinashhm/the-welding-defect-dataset-v2', repo_type='dataset', local_dir=r'$env:USERPROFILE\Downloads\welding-defect-dataset-v2', max_workers=2)"
```

Each split contains an `images` folder and a `labels` folder. An image and its annotation file share the same filename stem. Each annotation row stores a class ID and four normalized values for the box center, width, and height.

## Planned Experiments

| Experiment | Processing steps |
| --- | --- |
| Baseline | Grayscale conversion and Otsu thresholding |
| Contrast enhancement | Grayscale conversion, contrast enhancement, and Otsu thresholding |
| Morphology | Grayscale conversion, contrast enhancement, Otsu thresholding, and morphological filtering |

For each experiment, connected-component analysis converts regions in the binary image into candidate bounding boxes.

## Planned Evaluation

We will inspect examples from `train`, select processing parameters on `valid`, and report final results on `test` with the parameters fixed. Predictions will be matched one-to-one with reference `Defect` boxes using an Intersection over Union (IoU) threshold of 0.50.

We will report precision and recall for each experiment and show examples of correct detections, missed defects, and false detections.
