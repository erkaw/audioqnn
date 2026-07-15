# VQC Simulation sama Buat Deteksi Suara di RPi5B

Install : 
~~~
pip3 install pennylane pandas librosa numpy scikit-learn joblib matplotlib sounddevice RPLCD
~~~

## UrbanSound8K Dataset

### Download Instructions

1. Visit the UrbanSound8K dataset website: [https://urbansounddataset.weebly.com/urbansound8k.html](https://urbansounddataset.weebly.com/urbansound8k.html)
2. Download the dataset
3. Extract and place the files in the `dataset` folder of this project

### Dataset Information

UrbanSound8K is a dataset of 8,732 labeled sound excerpts of urban sounds from 10 classes.

## Real-Time Inference

The inference script writes every prediction to CSV by default at `results/inference_results.csv`.

For Linux or Raspberry Pi, install the provided systemd unit and adjust the paths inside the service file to match your install location:

```bash
sudo cp audio-vqc-inference.service /etc/systemd/system/audio-vqc-inference.service
sudo systemctl daemon-reload
sudo systemctl enable audio-vqc-inference.service
sudo systemctl start audio-vqc-inference.service
sudo systemctl status audio-vqc-inference.service
```

If needed, pass a custom CSV path when starting manually:

```bash
python inference.py --csv /var/log/audio-vqc/inference_results.csv
```

## Visualization

To generate the quantum circuit and the hybrid PyTorch pipeline diagram:

```bash
python visualize_pipeline.py --train-file train.py --output-dir results/visualizations
```

This will create:

- `results/visualizations/vqc_circuit.png`
- `results/visualizations/vqc_circuit.txt`
- `results/visualizations/pipeline_diagram.png`

