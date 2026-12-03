import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from legacy_h import R, NR, D, model, result, Counter, row  # noqa: E402

PID, F7, T3 = "P063", "Figure 7 (image)", "Table 3"
URL = "https://github.com/3DOM-FBK/3D-forest-semantic-segmentation"
DS_EV = "The multispectral point cloud dataset used in this study is presented in Figure 2 and is publicly available as the first forest MS-LiDAR benchmark dataset for use in future research"
ROWS = [
    R("task", "component_segmentation", 1, "Abstract", "segment forests into six components: ground, low vegetation, trunks, branches, foliage, and woody debris"),
    R("output_unit", "tree_points;tree_component", 1, "Abstract", "segment forests into six components: ground, low vegetation, trunks, branches, foliage, and woody debris",
      note="per-point classes, including trunk, branch and foliage points"),
    R("tree_setting", "natural_forest", 4, "Sec. 3", "The case studies are four biodiverse natural forest regions located in Espoonlahti in southern Finland"),
    R("tree_taxa", "mixed boreal species (pine, spruce, birch, maple, aspen, rowan, oak, lime, alder)", 4, "Sec. 3",
      "close to 20 different tree species available, the most common are pine, spruce, birch, maple, aspen, rowan, oak, lime, and alder"),
    R("study_area", "Espoonlahti, southern Finland", 4, "Sec. 3", "The case studies are four biodiverse natural forest regions located in Espoonlahti in southern Finland"),
    D("biome", "boreal", "Espoonlahti, southern Finland; coded from the study area"),
    R("platform", "airborne", 4, "Sec. 3", "acquired in July 2023 in leaf-on condition by the helicopter-mounted HeliALS multispectral LiDAR system"),
    R("sensors", "lidar", 6, "Table 2", "Wavelength (nm) 1550 905 532", note="three-wavelength (multispectral) airborne laser scanning"),
    R("point_density", "1198.19", 7, "Sec. 4", "The average point density of the resulting multispectral point clouds is 1198.19 points/m", unit="pts/m2", note="merged multispectral point cloud"),
    R("annotation_type", "point_label", 6, "Sec. 3", "Ground truth data are created manually in six classes (ground, low vegetation, trunk, branches, foliage, and woody debris)"),
    R("dataset_name", "forest MS-LiDAR benchmark dataset (Espoonlahti, Finland; four natural forest plots, 9,601,494 labelled points)", 6, "Sec. 3", DS_EV, item="dataset1"),
    R("dataset_role", "train_test", 6, "Sec. 3", "The dataset is divided into training and test sets with a ratio of 4:1", item="dataset1", note="two test plots (Fig. 8, p. 11)"),
    R("dataset_public", "yes", 6, "Sec. 3", DS_EV, item="dataset1", note="Sec. 1 (p. 2) states release once the paper is accepted; no dataset URL in preprint"),
]
M = [
    ("model1", "KPConv", "cnn_baseline", "cnn", "kernel point convolution network", "Sec. 4.2",
     "We utilized the open-source PyTorch implementation of KPConv",
     "trained for 300 epochs with SGD and lr 0.01 (Sec. 4.2, p. 9); initialisation not stated",
     "point-convolution network; best-performing model in the preprint", "79.10", "85.6", "97.68", True),
    ("model2", "Superpoint Transformer (SPT)", "transformer_baseline", "hierarchical_vit", "Superpoint Transformer", "Sec. 4.3",
     "The PyTorch-based Superpoint Transformer",
     "trained for 400 epochs with AdamW and lr 0.1 (Sec. 4.3, p. 9); initialisation not stated",
     "attention on hierarchical superpoint graphs", "51.02", "54.27", "92.21", False),
    ("model3", "Point Transformer V3 (PTv3)", "transformer_baseline", "pure_vit", "Point Transformer V3", "Sec. 4.4",
     "Point transformer V3 represents the latest advancement in the point transformer model series",
     "trained for 800 epochs with AdamW and lr 0.01 (Sec. 4.4, p. 9); initialisation not stated",
     "point-cloud transformer; best-scoring transformer on trunk IoU", "65.16", "53.98", "88.42", False),
    ("model4", "Random forest", "other_baseline", "classical", "random forest on point features", "Sec. 4.5",
     "The main parameters for the RF classifier are set as follows",
     "classical model", "classical machine learning", "31.58", "36.63", "83.89", False),
]
res = Counter("res")
ST_TRUNK = "Figure 7: two test plots; input coordinates + SWIR + NIR + green; trunk class"
ST_ALL = "Figure 7: two test plots; input coordinates + SWIR + NIR + green; six classes"
for item, name, role, cat, bb, loc, ev, snote, cnote, trunk_iou, miou, oa, hl in M:
    ROWS += model(item, name, role, cat, bb, None, None, 9, loc, ev, pre_status="not_reported", pre_note="not stated", strat_note=snote, cat_note=cnote)
    ROWS += result(res(), "iou", item, "dataset1", trunk_iou, 11, F7, f"Figure 7 Trunk IoU {name} {trunk_iou}", setting=ST_TRUNK,
                   note="trunk class (first eligible tree component; six-class mIoU includes ground and low vegetation)")
    ROWS += result(res(), "miou", item, "dataset1", miou, 11, F7, f"Figure 7 six-class mIoU {name} {miou}", setting=ST_ALL, headline=hl,
                   note="six classes (includes ground and low vegetation; non-primary under protocol 6.3)")
    ROWS += result(res(), "oa", item, "dataset1", oa, 11, F7, f"Figure 7 six-class OA {name} {oa}", setting=ST_ALL,
                   note="six classes (includes ground and low vegetation; non-primary under protocol 6.3)")
nums_coord, ev_coord = row(PID, 13, r"^\s*Coordinates\s+")
assert len(nums_coord) == 10, nums_coord
ROWS += result(res(), "iou", "model1", "dataset1", nums_coord[2], 13, T3, ev_coord, setting="Table 3: KPConv input coordinates only; trunk class", note="trunk class")
ROWS += result(res(), "miou", "model1", "dataset1", nums_coord[6], 13, T3, ev_coord, setting="Table 3: KPConv input coordinates only; six classes", note="six classes")
ROWS += result(res(), "oa", "model1", "dataset1", nums_coord[9], 13, T3, ev_coord, setting="Table 3: KPConv input coordinates only; six classes", note="six classes")
ROWS += [
    R("limitations", "Limited number of annotated point clouds for training and evaluation; generalisability to unseen datasets and incidence-angle-independent radiometric calibration remain open",
      15, "Sec. 7", "a limited number of point clouds are annotated and used for training and evaluation of the results"),
    R("code_url", URL, 7, "Sec. 4", "The entire code for our study is developed in Python and is publicly available at https://github.com/3DOM-FBK/3D-forest-semantic-"),
    R("code_available", "yes", 7, "Sec. 4", "The entire code for our study is developed in Python and is publicly available at https://github.com/3DOM-FBK/3D-forest-semantic-"),
    R("weights_available", "yes", 10, "Sec. 5.1", "The pretrained KPConv weights are available in our GitHub repository and can be used as initial weights for training in future studies"),
    R("data_available", "yes", 6, "Sec. 3", DS_EV, note="Sec. 1 (p. 2) states release once the paper is accepted; no dataset URL in preprint"),
    D("notes", "Extracted from arXiv:2507.08025v1 (8 July 2025). Figure 7 (p. 11, image) compares KPConv, SPT, PTv3 and RF on the three-wavelength input across six classes; six-class mIoU and OA include ground and low vegetation so trunk IoU (first eligible tree component) is primary under protocol 6.3. Table 3 (p. 13) gives the KPConv spectral ablation (trunk IoU 79.09 vs 79.10 in Fig. 7; coordinates-only trunk IoU 60.87, mIoU 51.87, OA 89.82). KPConv took about ten times longer than SPT and PTv3 (Sec. 6, p. 13).", "Sec. 5 to 6, Fig. 7 and Table 3 (pp. 10 to 13)"),
]
