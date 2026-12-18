# ReNF: Rethinking the Design of Neural Long-Term Time Series Forecasters. 

<p align="center">
<a href="https://icml.cc/"><img src="https://img.shields.io/badge/ICML-2026-blue.svg"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg?logo=github"></a>
<a href="https://arxiv.org/abs/2509.25914v6"><img src="https://img.shields.io/badge/arXiv-2509.25914v6-orange?logo=arXiv"></a>
</p>

https://arxiv.org/html/2509.25914v6
https://img.shields.io/github/license/Luoauoa/ReNF

This is the official implementation of ReNF: Rethinking the Design of Neural Long-Term Time Series Forecasters.

**ReNF has been accepted by ICML2026.**

**We further observe that our model can be interpreted as a looped neural network with intermediate supervision**

## Follow-up Research

Our follow-up study, [**FCIG: Learning to Forecast on Convolution-Induced Geometry**](https://github.com/Luoauoa/FCIG), connects delay-coordinate embedding and Koopman theory with neural forecasting. Using the BDO backbone, FCIG learns coordinates for prediction whose temporal geometry can be analyzed.

## Quick Start

1. **Download datasets** from [Google Drive](https://drive.google.com/file/d/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot/view?usp=drive_link) or [Baidu Cloud](https://pan.baidu.com/s/11AWXg1Z6UwjHzmto4hesAA?pwd=9qjr)

2. **Update dataset paths** in the `scripts/` directory to match your local setup

3. **Run experiments** using the provided scripts:
   ```bash
   bash ./scripts/traffic.sh      # Traffic dataset
   bash ./scripts/electricity.sh  # Electricity dataset
   bash ./scripts/weather.sh     # Weather dataset
   # ... other datasets available
   ```
## Note on adapting for other backbones.
To adapt BDO to other backbones, such as a transformer-based forecaster. It should identify the `minimum but useful forecasting block` as the sub-forecaster.

That means the sub-forecaster is at least already capable of generating moderately good forecasts. Then, applying BDO to connect these sub-forecasters can probably lead to better results when compared with the original version.

## Cite
```bibtex
@article{lu2025renf,
  title={ReNF: Rethinking the Design Space of Neural Long-Term Time Series Forecasters},
  author={Lu, Yihang and Meng, Xianwei and Chen, Enhong},
  journal={arXiv preprint arXiv:2509.25914},
  year={2025}
}
```
