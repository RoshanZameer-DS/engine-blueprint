# Engine blueprint

A 3D cutaway of a jet engine that you can watch age. Press Play and the sections change colour as their sensors move, the predicted cycles left count down, and the call goes from **Healthy** to **Plan the shop visit** to **Pull now**.

**Live: https://roshanzameer-ds.github.io/engine-blueprint/**

![Engine blueprint](preview.png)

- Drag to turn the engine, click a part to see its sensors.
- The chart sets the prediction against what actually happened, for 100 engines that ran to failure.
- Every prediction comes from a model that did not train on the engine shown.
- One self-contained page: hand-written WebGL, no libraries, works offline.

## Build

Uses the data and out-of-fold predictions from [aviation-engine-predictive-maintenance](https://github.com/RoshanZameer-DS/aviation-engine-predictive-maintenance). Clone it, run its data download, point `ENGINE_SRC` at it, then:

```
python build.py
python -m pytest -q
```

## Data

NASA C-MAPSS turbofan degradation simulation (Saxena, Goebel et al., NASA Ames Prognostics Center of Excellence), set FD001. Colour shows how far a section's sensors have moved from that engine's first 20 cycles. The artwork is illustrative.

Independent demo, not affiliated with any company.
