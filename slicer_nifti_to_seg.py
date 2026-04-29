import sys
import os
import json
import re

import slicer

def _iter_segment_ids(segmentation):
    # Slicer API differences: sometimes returns vtkStringArray, sometimes tuple/list
    ids = segmentation.GetSegmentIDs()
    if isinstance(ids, (list, tuple)):
        for sid in ids:
            yield sid
        return
    # vtkStringArray-like
    try:
        n = ids.GetNumberOfValues()
        for i in range(n):
            yield ids.GetValue(i)
    except Exception:
        # last resort: try python iteration
        try:
            for sid in ids:
                yield sid
        except Exception:
            return

def _load_label_names(path: str):
    """Load mapping {"1": "Liver", ...}. Returns dict[str,str]."""
    if not path or not isinstance(path, str):
        return {}
    path = os.path.abspath(path)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 处理 nnU-Net 的 dataset.json 格式 (labels 字段)
        if isinstance(data, dict) and "labels" in data:
            data = data["labels"]
            
        out = {}
        if isinstance(data, dict):
            for k, v in data.items():
                out[str(k)] = str(v)
        return out
    except Exception:
        return {}

def _rename_segments(segmentationNode, label_map):
    # 修改处：这里接收的是已经读取好的字典，不再进行路径检查 
    if not label_map or not isinstance(label_map, dict):
        return

    seg = segmentationNode.GetSegmentation()
    for seg_id in _iter_segment_ids(seg):
        try:
            segment = seg.GetSegment(seg_id)
            if segment is None:
                continue
            
            name = segment.GetName()
            key = None
            try:
                # 尝试从名字中解析数字
                key = str(int(float(name)))
            except Exception:
                # 尝试从标签值 Tag 中解析
                try:
                    ok, lv = segment.GetTag("LabelValue")
                    if ok:
                        key = str(int(float(lv)))
                except Exception:
                    key = None
            
            if key is not None and key in label_map:
                segment.SetName(str(label_map[key]))
        except Exception:
            continue

def _compute_segment_statistics(seg_node, image_node, out_csv):
    if not out_csv:
        return False
    try:
        import SegmentStatistics
    except Exception as e:
        print(f"[WARN] SegmentStatistics not available: {e}")
        return False
    try:
        try:
            # Ensure closed surface representation exists for CS stats
            seg_node.CreateClosedSurfaceRepresentation()
        except Exception:
            pass
        segStatLogic = SegmentStatistics.SegmentStatisticsLogic()
        paramNode = segStatLogic.getParameterNode()
        paramNode.SetParameter("Segmentation", seg_node.GetID())
        paramNode.SetParameter("ScalarVolume", image_node.GetID())
        for key in [
            "LabelmapSegmentStatisticsPlugin.enabled",
            "ScalarVolumeSegmentStatisticsPlugin.enabled",
            "ClosedSurfaceSegmentStatisticsPlugin.enabled",
        ]:
            try:
                paramNode.SetParameter(key, "True")
            except Exception:
                pass
        segStatLogic.computeStatistics()
        tableNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", "SegmentStatistics")
        segStatLogic.exportToTable(tableNode)
        slicer.util.saveNode(tableNode, out_csv)
        return True
    except Exception as e:
        print(f"[WARN] SegmentStatistics failed: {e}")
        return False

def main(argv):
    if len(argv) < 4:
        raise RuntimeError(
            "Args: <image_nifti> <mask_nifti> <out_image_nrrd> <out_seg_nrrd> [label_names.json] [out_stats_csv]"
        )

    image_path = argv[0]
    mask_path = argv[1]
    out_image = argv[2]
    out_seg = argv[3]
    label_names_json = argv[4] if len(argv) >= 5 else ""
    out_stats_csv = argv[5] if len(argv) >= 6 else ""

    try:
        slicer.mrmlScene.Clear(0)
    except Exception:
        pass

    ok1, image_node = slicer.util.loadVolume(image_path, returnNode=True)
    if not ok1:
        raise RuntimeError(f"Failed to load image: {image_path}")

    ok2, label_node = slicer.util.loadLabelVolume(mask_path, returnNode=True)
    if not ok2:
        raise RuntimeError(f"Failed to load label: {mask_path}")

    seg_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Segmentation")
    seg_node.SetReferenceImageGeometryParameterFromVolumeNode(image_node)

    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(label_node, seg_node)

    # 修改处：先加载字典，再传给重命名函数 
    label_dict = _load_label_names(label_names_json)
    _rename_segments(seg_node, label_dict)

    slicer.util.saveNode(image_node, out_image)
    slicer.util.saveNode(seg_node, out_seg)
    if out_stats_csv:
        out_stats_csv = os.path.abspath(out_stats_csv)
        out_dir = os.path.dirname(out_stats_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        _compute_segment_statistics(seg_node, image_node, out_stats_csv)

    slicer.app.exit(0)

if __name__ == "__main__":
    args = sys.argv
    if "--" in args:
        idx = args.index("--")
        user_args = args[idx + 1 :]
    else:
        user_args = args[1:]
    main(user_args)
