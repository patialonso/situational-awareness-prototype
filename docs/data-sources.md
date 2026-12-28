# Recording provenance and usage

The original course prototype used 58 individual WAV clips and three historical pre-mixed clips. The manifest retains their provenance, original source identifiers, preprocessing notes, and two unavailable placeholder entries. The pre-mixed clips are excluded by the final application/training pipeline and are not necessary for the demo. This repository does **not** redistribute the WAVs. The importer is for restoring the original course recordings from a copy you already lawfully have; it does not download data or grant redistribution rights.

| Source | Original individual clips | Source / rights information |
| --- | ---: | --- |
| ESC-50, Karol J. Piczak (2015) | 25 | [Dataset and attribution](https://github.com/karolpiczak/ESC-50); dataset generally CC BY-NC 3.0, with ESC-10 subset exceptions; consult the upstream per-clip credits. |
| MIMII, Harsh Purohit et al. (2019), Hitachi | 29 | [Dataset, DOI 10.5281/zenodo.3384388](https://zenodo.org/records/3384388); CC BY-SA 4.0. |
| ToyADMOS2, Harada et al. (2021) | 1 | Original manifest identifies CC BY-NC-SA; check the original dataset version and terms before any redistribution. |
| InSight SEIS via IRIS/EarthScope FDSN | 3 | Original manifest identifies NASA/JPL/CNES and the S0173a marsquake. Verify the archive's citation and data-use terms before redistributing. |

See `manifest.csv` for each clip and `recording-checksums.json` for checksums of the submitted individual WAV files. The original course preprocessing produced 5-second mono, 44.1 kHz signals normalised to −3 dBFS; seismic clips were accelerated as documented in the manifest. These signals are proxies, not contact-vibration measurements recorded in an actual lava tube.

No blanket open-source licence has been applied to the team code, model or third-party assets. Obtain agreement from the other team members and confirm course rules and applicable dataset/model rights before making the repository public or licensing it for reuse. Keep the original audio, research participant data and interview materials private unless there is a specific lawful permission to publish them.
