# What helps fit an object?

[BlenderProc](https://github.com/DLR-RM/BlenderProc) can supply synthetic measurements from a proposed scene. A fitting loop also needs an observation of the real object, a correspondence between the two, an error measure and a rule for changing the model.

For example, the synthetic cabinet in [the demo](../examples/demo.py) is 12 cm too far right. The observed points on its two side panels determine a better centre. The checker then measures whether its silhouette and distance to the scan improve. That correction assumes a known cabinet and labeled sides.

## What SceneWrite does today

| Evidence | Implemented | Potential next use |
|---|---|---|
| Camera pose | Import calibrated camera matrices and check Blender projection | Refine a suspect pose on separate static landmarks before editing objects |
| Segmentation | Compare rendered first-hit part IDs with reviewed boolean masks. [SAM example](../examples/sam_mask.py) proposes masks | Optimize object translation and dimensions against silhouettes across several views |
| Geometry | Measure median and 90th percentile distance from scan points to the mesh | Compare registered depth and scan normals to constrain visible faces |
| BlenderProc | [Small render test](../examples/blenderproc_passes.py) exports class labels, camera Z, normals, K and camera-to-world pose | Feed matched passes into a numerical fitting loop |
| Appearance | Render simple material colours and retain registered images for review | Fit albedo, UVs, lights or roughness with geometry fixed |

The current production audit uses Blender mesh ray casting and a spatial index. It runs without BlenderProc. Only the synthetic example performs a parameter update. The project has no general inverse renderer or automatic texture optimizer.

## Example workflow for a lab desk

1. **Check the camera first.** Project the corners of a door and fixed wall details. A consistent shift across unrelated objects can indicate a timing or calibration error. A pose label exported by a simulator is known by construction. Estimating the pose in a real photo is a separate task.
2. **Associate the desk.** Give the desk a stable part ID. Prompt SAM on rectified frames, inspect each visible outline and correct masks by hand where needed. A semantic class such as desk can cover several instances. A box prompt cannot establish identity across views.
3. **Fit shape on working views.** Start with constrained parameters such as desk centre, yaw, width and height. Compare silhouette IoU, visible depth differences and angles between corresponding normals. Try a change on a copy, render again and reject it if scan fit or other supported views degrade.
4. **Fit appearance after geometry.** Compare only corresponding visible surface pixels. Account for exposure, white balance, shadows and specular highlights. Use normals to select near-frontal views and depth to reject projections onto hidden surfaces. Rectify texture patches into the UV map and check them from another view under different light. A single photograph cannot uniquely separate surface colour from illumination.
5. **Verify once on reserved views.** Keep the baseline and revision IDs, camera settings, residuals by object and unsupported regions. A better pixel match alone cannot demonstrate metric accuracy.

[Depth and ray distance differ](https://github.com/DLR-RM/BlenderProc/blob/main/docs/tutorials/renderer.md). Compare camera Z to camera Z. Transform normal vectors to a common frame and decode the renderer's channel convention before taking dot products. The sample saves the native BlenderProc normal pass unchanged. Exclude invalid depth, moving objects, glass and uncertain boundaries when interpreting residuals.
