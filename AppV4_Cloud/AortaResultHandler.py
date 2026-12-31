# AppV4_Cloud/AortaResultHandler.py
# -*- coding: utf-8 -*-
"""
主动脉分系统结果统一处理模块。

职责：
1. 分析成功时调用 AortaDatabaseManager 入库，并根据模式显示结果滑窗（静默模式不弹）。
2. 分析失败/入库失败时写入失败日志，并根据模式显示失败滑窗（静默模式不弹）。
3. 手动仅完成分割时显示分割完成滑窗（不入库，等待分类完成后再入库）。
4. 处理滑窗“查看细节”回调：成功打开分系统病例/结果，失败显示失败详情弹窗。
"""
import logging
import traceback

from PyQt5.QtWidgets import QMessageBox

from AortaSegmentation import get_aorta_failure_logger
from aorta_slide_window import AortaSlideWindow

logger = logging.getLogger(__name__)


def _get_field(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class AortaResultHandler:
    """主动脉分析结果后处理器"""

    def __init__(self, app_manager):
        self.app_manager = app_manager
        self.logger = logging.getLogger(__name__)

    # ==================== 模式判断 ====================

    def _suppress_notification(self, source='main') -> bool:
        """静默模式仅抑制后台自动任务的通知，手动交互操作始终给出反馈"""
        if source != 'main':
            return False
        return bool(getattr(self.app_manager, 'silent_mode', False))

    # ==================== 滑窗管理 ====================

    def _close_existing_slide(self):
        slide = getattr(self.app_manager, 'aorta_slide_window', None)
        if slide is not None:
            try:
                slide.close()
            except Exception:
                self.logger.debug("[AortaResultHandler] 关闭旧滑窗失败", exc_info=True)

    def _show_slide(self, info: dict):
        if self.app_manager is None:
            return
        closer = getattr(self.app_manager, '_close_aorta_progress_window', None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass
        self._close_existing_slide()
        try:
            AortaSlideWindow(
                info,
                view_detail_callback=self._on_slide_detail,
                app_manager=self.app_manager,
            )
        except Exception:
            self.logger.exception("[AortaResultHandler] 显示主动脉结果滑窗失败")

    def _on_slide_detail(self, info: dict):
        """滑窗“查看细节”回调"""
        if not info:
            return

        if info.get('failed'):
            stage = info.get('stage', '分析失败') or '分析失败'
            lines = [
                f"StudyInstanceUID: {info.get('study_uid', 'UNKNOWN') or 'UNKNOWN'}",
                f"患者ID: {info.get('patient_id', 'N/A') or 'N/A'}",
                f"文件夹名: {info.get('folder_name', 'N/A') or 'N/A'}",
                f"分割是否完成: {'是' if info.get('seg_done') else '否'}",
                f"分类是否完成: {'是' if info.get('cls_done') else '否'}",
                f"失败阶段: {stage}",
                f"失败原因: {info.get('reason', 'Null') or 'Null'}",
                f"日志文件: {info.get('log_path', '') or get_aorta_failure_logger().log_path}",
                f"本时间段失败总数: {get_aorta_failure_logger().get_failure_count()}",
            ]
            QMessageBox.warning(None, f"主动脉分系统{stage}", "\n".join(lines))
            return

        study_uid = info.get('study_uid')
        if self.app_manager is not None and hasattr(self.app_manager, 'open_aorta_result'):
            try:
                self.app_manager.open_aorta_result(study_uid, slide_info=info)
                return
            except Exception:
                self.logger.exception("[AortaResultHandler] 打开主动脉病例详情失败")

        QMessageBox.information(None, "提示", f"无法打开病例详情：{study_uid}")

    # ==================== 结果信息构造 ====================

    def _build_success_info(self, result) -> dict:
        metadata = getattr(result, 'metadata', None) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        cls_res = getattr(result, 'classification', None)
        patient_id = metadata.get('PatientID', 'N/A') or 'N/A'
        return {
            'study_uid': str(getattr(result, 'study_uid', '') or metadata.get('StudyInstanceUID', '') or ''),
            'patient_id': patient_id,
            'folder_name': getattr(result, 'folder_name', '') or '',
            'seg_done': getattr(result, 'mask', None) is not None,
            'cls_done': cls_res is not None,
            'prob_class_0': float(_get_field(cls_res, 'prob_class_0', 0.0) or 0.0),
            'prob_class_1': float(_get_field(cls_res, 'prob_class_1', 0.0) or 0.0),
            'prob_class_2': float(_get_field(cls_res, 'prob_class_2', 0.0) or 0.0),
            'predicted_class': int(_get_field(cls_res, 'predicted_class', -1) if _get_field(cls_res, 'predicted_class', -1) is not None else -1),
            'class_name': _get_field(cls_res, 'class_name', '') or '',
            'failed': False,
        }

    def _build_failure_info(self, study_uid, folder_name, stage, reason,
                            result=None, metadata=None) -> dict:
        failure_logger = get_aorta_failure_logger()
        meta = metadata or getattr(result, 'metadata', None) or {}
        if not isinstance(meta, dict):
            meta = {}

        if result is not None:
            seg_done = getattr(result, 'mask', None) is not None
            cls_res = getattr(result, 'classification', None)
            cls_done = cls_res is not None
        else:
            cls_res = None
            seg_done = stage in ('分类失败', '入库失败')
            cls_done = stage == '入库失败'

        info = {
            'study_uid': str(study_uid or meta.get('StudyInstanceUID', '') or ''),
            'patient_id': str(meta.get('PatientID', 'N/A') or 'N/A'),
            'folder_name': folder_name or getattr(result, 'folder_name', '') or '',
            'seg_done': bool(seg_done),
            'cls_done': bool(cls_done),
            'failed': True,
            'stage': stage,
            'reason': reason if reason else 'Null',
            'log_path': failure_logger.log_path,
        }
        if cls_done and cls_res is not None:
            info.update({
                'prob_class_0': float(_get_field(cls_res, 'prob_class_0', 0.0) or 0.0),
                'prob_class_1': float(_get_field(cls_res, 'prob_class_1', 0.0) or 0.0),
                'prob_class_2': float(_get_field(cls_res, 'prob_class_2', 0.0) or 0.0),
                'predicted_class': int(_get_field(cls_res, 'predicted_class', -1) if _get_field(cls_res, 'predicted_class', -1) is not None else -1),
                'class_name': _get_field(cls_res, 'class_name', '') or '',
            })
        return info

    # ==================== 对外接口 ====================

    def handle_success(self, result, source='main') -> bool:
        """
        处理完整分析成功结果（分割+分类）：
        - 入库；入库失败按“入库失败”处理；
        - 正常/手动模式显示成功滑窗；静默后台模式不弹窗。
        """
        if result is None:
            return False

        study_uid = str(
            getattr(result, 'study_uid', '')
            or (getattr(result, 'metadata', None) or {}).get('StudyInstanceUID', '')
            or ''
        )
        folder_name = getattr(result, 'folder_name', '') or ''
        metadata = getattr(result, 'metadata', None) or {}

        db = getattr(self.app_manager, 'aorta_db', None)
        if db is None:
            reason = "主动脉数据库管理器未初始化"
            self.logger.error("[AortaResultHandler] %s", reason)
            self.handle_failure(study_uid, folder_name, "入库失败", reason,
                                source=source, result=result, metadata=metadata)
            return False

        try:
            device_id = 'UNKNOWN'
            branch_name = 'UNKNOWN'
            if hasattr(self.app_manager, '_get_device_id'):
                device_id = self.app_manager._get_device_id(metadata)
            if hasattr(self.app_manager, '_get_branch_name'):
                branch_name = self.app_manager._get_branch_name()
            db.save_result(result, device_id=device_id, branch_name=branch_name)
        except Exception as e:
            reason = str(e) if str(e) else traceback.format_exc()
            self.logger.error("[AortaResultHandler] 主动脉结果入库失败: %s", reason)
            self.handle_failure(study_uid, folder_name, "入库失败", reason,
                                source=source, result=result, metadata=metadata)
            return False

        self.logger.info("[AortaResultHandler] 主动脉结果入库成功: study_uid=%s, source=%s",
                         study_uid[:40], source)

        if not self._suppress_notification(source):
            info = self._build_success_info(result)
            self._show_slide(info)
        return True

    def handle_failure(self, study_uid, folder_name, stage, reason,
                       source='main', result=None, metadata=None):
        """处理分析失败/入库失败：写失败日志，正常/手动模式显示失败滑窗"""
        failure_logger = get_aorta_failure_logger()
        failure_logger.record_failure(
            study_uid=study_uid,
            folder_name=folder_name,
            stage=stage,
            reason=reason,
        )
        self.logger.error("[AortaResultHandler] 主动脉分系统%s: study_uid=%s, folder=%s, reason=%s",
                          stage, study_uid, folder_name, reason)

        if self._suppress_notification(source):
            return

        info = self._build_failure_info(study_uid, folder_name, stage, reason,
                                        result=result, metadata=metadata)
        self._show_slide(info)

    def handle_manual_segmentation_only(self, case_info: dict):
        """
        手动仅完成分割（未分类）：不入库，显示“分割完成、分类未完成”滑窗。
        """
        case_info = dict(case_info or {})
        metadata = case_info.get('metadata') or {}
        if not isinstance(metadata, dict):
            metadata = {}
        info = {
            'study_uid': str(case_info.get('study_uid') or metadata.get('StudyInstanceUID', '') or ''),
            'patient_id': str(case_info.get('patient_id') or metadata.get('PatientID', 'N/A') or 'N/A'),
            'folder_name': case_info.get('folder_name') or '',
            'seg_done': True,
            'cls_done': False,
            'failed': False,
            'manual_seg_only': True,
            'case_info': {
                'study_uid': str(case_info.get('study_uid') or ''),
                'study_dir': case_info.get('study_dir') or '',
                'file_list': list(case_info.get('file_list') or []),
                'folder_name': case_info.get('folder_name') or '',
                'metadata': metadata,
            },
        }
        self._show_slide(info)
