# welding-defect-detection

## Dataset

This project uses [The Welding Defect Dataset v2](https://huggingface.co/datasets/avinashhm/the-welding-defect-dataset-v2/tree/main). The images and their YOLO-format bounding-box annotations are organized into `train`, `valid`, and `test` folders.

To download the dataset on Windows, run these commands in PowerShell:

```powershell
py -m pip install huggingface_hub
py -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='avinashhm/the-welding-defect-dataset-v2', repo_type='dataset', local_dir=r'$env:USERPROFILE\Downloads\welding-defect-dataset-v2', max_workers=2)"
```

The dataset is saved to `Downloads\welding-defect-dataset-v2` and kept outside the GitHub repository.
