# projects/occ_plugin/datasets/nuscenes_occ_dataset.py
# --- 最终的、完整的、已修复的版本 ---

import os
import numpy as np
import torch
import tempfile
from pyquaternion import Quaternion
import json
import math
import mmcv # <-- Add this line
import numpy as np
import torch
import tempfile
import os.path as osp
from mmcv.utils import print_log
from mmdet.datasets import DATASETS
from mmcv.parallel import DataContainer as DC
from mmdet.datasets import DATASETS
from mmdet3d.datasets import NuScenesDataset
from mmdet3d.core.bbox import (BaseInstance3DBoxes, LiDARInstance3DBoxes, CameraInstance3DBoxes)

from projects.occ_plugin.utils.formating import format_SC_results, format_SSC_results


# --- 辅助函数 ---

def _unwrap_dc(x):
    """从DataContainer中提取数据。"""
    return x.data if isinstance(x, DC) else x

def _as_lidar_boxes_robust(boxes):
    """
    健壮的转换函数：将输入转换为LiDARInstance3DBoxes，并自动推断维度。
    这是修复AssertionError的关键。
    """
    boxes = _unwrap_dc(boxes)
    if boxes is None:
        # 如果输入为空，返回一个标准的、空的9维box对象
        return LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9)
    
    if isinstance(boxes, LiDARInstance3DBoxes):
        return boxes
        
    if isinstance(boxes, (torch.Tensor, np.ndarray)):
        if isinstance(boxes, np.ndarray):
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
        
        boxes = boxes.reshape(-1, boxes.shape[-1])
        
        # 如果是空的，同样返回一个标准的空box对象
        if boxes.shape[0] == 0:
            return LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9)

        # 从数据本身推断维度 (7或9)
        box_dim = boxes.shape[-1]
        if box_dim not in [7, 9]:
            # 对于无效维度，打印警告并返回空box，而不是让程序崩溃
            print(f"警告: 无效的box维度 {box_dim}，将视为空box。")
            return LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9)

        # 使用推断出的维度来创建对象
        return LiDARInstance3DBoxes(boxes.contiguous(), box_dim=box_dim)
        
    # 对于无法处理的类型，返回一个安全的空对象
    return LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9)


def _pick_gt(results):
    """从结果字典中提取真值框和标签。"""
    gt_b = results.get('gt_bboxes_3d', None)
    gt_l = results.get('gt_labels_3d', None)
    if gt_b is None or gt_l is None:
        ann = results.get('ann_info', {}) or {}
        if gt_b is None:
            gt_b = ann.get('gt_bboxes_3d', None)
        if gt_l is None:
            gt_l = ann.get('gt_labels_3d', None)
    
    gt_b = _as_lidar_boxes_robust(gt_b)
    gt_l = _unwrap_dc(gt_l)
    return gt_b, gt_l


def _wrap_gt_into_results(results, gt_b, gt_l):
    """将真值框和标签包装成DataContainer并放回结果字典。"""
    results['gt_bboxes_3d'] = DC(gt_b, cpu_only=True)
    results['gt_labels_3d'] = DC(
        gt_l if isinstance(gt_l, torch.Tensor)
        else torch.as_tensor(gt_l, dtype=torch.long)
    )
    ann = results.get('ann_info', {}) or {}
    ann['gt_bboxes_3d'] = gt_b
    ann['gt_labels_3d'] = gt_l if isinstance(gt_l, torch.Tensor) else torch.as_tensor(gt_l, dtype=torch.long)
    results['ann_info'] = ann
    return results

def _sanitize_boxes_anywhere(obj):
    """递归地将所有LiDARInstance3DBoxes包装成DataContainer。"""
    if isinstance(obj, DC):
        return obj
    if isinstance(obj, LiDARInstance3DBoxes):
        return DC(obj, cpu_only=True)
    if isinstance(obj, dict):
        return {k: _sanitize_boxes_anywhere(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        new_list = [_sanitize_boxes_anywhere(v) for v in obj]
        return type(obj)(new_list)
    return obj

# --- 主数据集类 ---

@DATASETS.register_module()
class NuscOCCDataset(NuScenesDataset):
    def __init__(self, occ_size, pc_range, occ_root, use_semantic=False, **kwargs):
        super().__init__(**kwargs)
        # 确保 data_infos 存在且不为空
        if hasattr(self, 'data_infos') and self.data_infos:
            self.data_infos = list(sorted(self.data_infos, key=lambda e: e['timestamp']))
            if hasattr(self, 'load_interval') and self.load_interval > 1:
                self.data_infos = self.data_infos[:: self.load_interval]
        self.occ_size = occ_size
        self.pc_range = pc_range
        self.occ_root = occ_root
        self.use_semantic = use_semantic
        self._set_group_flag()

    def get_data_info(self, index):
        """
        准备所有送入pipeline的初始数据。
        这个版本确保了所有必需的键都存在。
        """
        info = self.data_infos[index]
        
        # 核心数据
        input_dict = dict(
            # 基本信息
            sample_idx=info['token'],
            pts_filename=info['lidar_path'],
            sweeps=info['sweeps'],
            timestamp=info['timestamp'] / 1e6,
            
            # 变换矩阵
            lidar2ego_translation=info['lidar2ego_translation'],
            lidar2ego_rotation=info['lidar2ego_rotation'],
            ego2global_translation=info['ego2global_translation'],
            ego2global_rotation=info['ego2global_rotation'],
            
            # 场景和token信息 (修复KeyError的关键)
            scene_token=info['scene_token'],
            lidar_token=info['lidar_token'],
            
            # 用于时序模型 (即使不用也最好保留)
            prev_idx=info.get('prev', None),
            next_idx=info.get('next', None),
            
            # 其他元数据
            occ_size=np.array(self.occ_size),
            pc_range=np.array(self.pc_range),
            
            # 关键：确保'curr'键被添加，其值为完整的 info 字典
            curr=info,
        )

        # 如果使用相机模态，准备所有相机相关的内外参
        if self.modality.get('use_camera', False):
            image_paths = []
            lidar2img_rts = []
            lidar2cam_rts = []
            cam_intrinsics = []
            lidar2cam_dic = {}
            for cam_type, cam_info in info['cams'].items():
                image_paths.append(cam_info['data_path'])
                
                # 计算激光雷达 -> 相机 的变换矩阵
                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t
                
                # 相机内参
                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                
                # 激光雷达 -> 图像 的变换矩阵
                lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                
                lidar2img_rts.append(lidar2img_rt)
                cam_intrinsics.append(viewpad)
                lidar2cam_rts.append(lidar2cam_rt.T)
                # 关键：确保 'lidar2cam_dic' 被正确填充
                lidar2cam_dic[cam_type] = lidar2cam_rt.T

            input_dict.update(dict(
                img_filename=image_paths,
                lidar2img=lidar2img_rts,
                cam_intrinsic=cam_intrinsics,
                lidar2cam=lidar2cam_rts,
                # 关键：确保 'lidar2cam_dic' 被添加到最终的数据字典中
                lidar2cam_dic=lidar2cam_dic,
            ))
        
        # 加载标注信息（仅在非测试模式下）
        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos
            
        return input_dict


    def __getitem__(self, idx):
        if self.test_mode:
            # --- 评估模式 ---
            # 直接准备并返回测试数据，不做任何多余的真值处理
            data = self.prepare_test_data(idx)
            # 确保即使是测试模式，也有一个空的 GT 占位符，以防后续代码意外访问
            gt_b = LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9)
            gt_l = torch.zeros((0,), dtype=torch.long)
            data = _wrap_gt_into_results(data, gt_b, gt_l)
            data = _sanitize_boxes_anywhere(data)
            return data

        else:
            # --- 训练模式 (保持原有逻辑) ---
            data = self.prepare_train_data(idx)
            if data is None:
                # 随机选择另一个样本来避免数据加载失败
                new_idx = self._rand_another(idx)
                return self.__getitem__(new_idx)
            
            # 确保 GT boxes 被正确包装
            gt_b, gt_l = _pick_gt(data)
            if gt_b is None:
                gt_b = LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9)
                gt_l = torch.zeros((0,), dtype=torch.long)
            data = _wrap_gt_into_results(data, gt_b, gt_l)
            data = _sanitize_boxes_anywhere(data)
            return data




    def prepare_train_data(self, index):
        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
        self.pre_pipeline(input_dict)
        results = self.pipeline(input_dict)
        return results

    def prepare_test_data(self, index):
        input_dict = self.get_data_info(index)
        self.pre_pipeline(input_dict)
        results = self.pipeline(input_dict)
        return results
    
    def _format_bbox_results(self, results, jsonfile_prefix):
        nusc_annos = {}
        mapped_class_names = self.CLASSES

        print('开始格式化检测结果...')
        
        for i, res in enumerate(mmcv.track_iter_progress(results)):
            sample_token = self.data_infos[i]['token']
            
            # 使用健壮的box转换函数
            boxes = self._custom_as_nusc_boxes(res.get('pts_bbox', {}))
            
            annos = []
            for box in boxes:
                name = mapped_class_names[box.label]
                attr = ''  # 简化处理
                
                nusc_anno = dict(
                    sample_token=sample_token,
                    translation=box.center,
                    size=box.wlh,
                    rotation=box.orientation.elements,
                    velocity=box.velocity[:2],
                    detection_name=name,
                    detection_score=box.score,
                    attribute_name=attr)
                annos.append(nusc_anno)
            
            nusc_annos[sample_token] = annos

        nusc_submissions = {
            'meta': self.modality,
            'results': nusc_annos,
        }
        
        mmcv.mkdir_or_exist(jsonfile_prefix)
        res_path = os.path.join(jsonfile_prefix, 'bbox_results.json')
        print(f'结果已写入: {res_path}')
        mmcv.dump(nusc_submissions, res_path)
        return res_path

    def _custom_as_nusc_boxes(self, result):
        try:
            from nuscenes.utils.data_classes import Box
        except ImportError:
            return []

        box_list = []
        if not isinstance(result, dict):
            return box_list

        boxes_3d = result.get('boxes_3d')
        scores_3d = result.get('scores_3d')
        labels_3d = result.get('labels_3d')

        if boxes_3d is None or scores_3d is None or labels_3d is None:
            return box_list
        
        box_tensor = _unwrap_dc(boxes_3d).tensor.clone().cpu()
        scores_3d = _unwrap_dc(scores_3d).clone().cpu()
        labels_3d = _unwrap_dc(labels_3d).clone().cpu()
        
        num_boxes = box_tensor.shape[0]
        
        for i in range(num_boxes):
            box_data = box_tensor[i]
            quat = Quaternion(axis=[0, 0, 1], radians=box_data[6].item())
            
            if box_tensor.shape[1] == 9:
                velocity = (box_data[7].item(), box_data[8].item(), 0.0)
            else:
                velocity = (0.0, 0.0, 0.0)
                
            nusc_box = Box(
                center=box_data[:3].tolist(),
                size=box_data[3:6].tolist(),
                orientation=quat,
                label=labels_3d[i].item(),
                score=scores_3d[i].item(),
                velocity=velocity,
            )
            box_list.append(nusc_box)
            
        return box_list

    def evaluate(self,
                 results,
                 metric='bbox',
                 logger=None,
                 jsonfile_prefix=None,
                 **kwargs):
        results_dict = {}
        
        # --- 1. 检测（Detection）评估 ---
        has_bbox_results = any('pts_bbox' in r for r in results)
        if has_bbox_results and metric and ('bbox' in metric or (isinstance(metric, list) and 'bbox' in metric)):
            print("\n--- 开始进行目标检测评估 (mAP, NDS) ---")
            
            if jsonfile_prefix is None:
                tmp_dir = tempfile.TemporaryDirectory()
                jsonfile_prefix = os.path.join(tmp_dir.name, 'results')
            else:
                tmp_dir = None
            
            res_path = self._format_bbox_results(results, jsonfile_prefix)
            
            eval_results = self._evaluate_single(res_path)
            results_dict.update(eval_results)

            if tmp_dir is not None:
                tmp_dir.cleanup()

        # --- 2. 占据（Occupancy）评估 ---
        has_occ_results = any('SC_metric' in r for r in results)
        if has_occ_results:
            print('\n--- 开始进行栅格占据评估 (mIoU) ---')
            total_hist = np.zeros((17, 17), dtype=np.float64)
            total_hist_occ = np.zeros((17, 17), dtype=np.float64)
            
            for result in results:
                if 'SC_metric' in result and result['SC_metric'] is not None:
                    total_hist += result['SC_metric']
                if 'SSC_metric_occ' in result and result['SSC_metric_occ'] is not None:
                    total_hist_occ += result['SSC_metric_occ']
            
            if any(r.get('SC_metric') is not None for r in results):
                print('--- 语义分割指标 (Segmentation) ---')
                SC_results = format_SC_results(total_hist, self.use_semantic)
                results_dict['mIoU_SC'] = SC_results['SC_mIoU']

            if any(r.get('SSC_metric_occ') is not None for r in results):
                print('--- 语义补全指标 (Completion) ---')
                SSC_results = format_SSC_results(total_hist_occ, self.use_semantic)
                results_dict['mIoU_SSC_occ'] = SSC_results['SSC_mIoU']

        return results_dict
    
    
    
    
#############11111111