# coding=utf-8
# AppV3_Xinyi/UI_view.py
"""
视图管理
"""
from MPR_view import MPRView, SingleView
from DcmProcessor import get_slice_fast
import logging


class ViewManager:
    """管理所有视图的创建、更新和交互"""

    def __init__(self,data_manager=None):
        self.data_manager = data_manager

        # 初始化所有视图，都传入DataManager
        self.mpr_views = {
            'axi': MPRView('axi', data_manager=data_manager),
            'sag': MPRView('sag', data_manager=data_manager),
            'cor': MPRView('cor', data_manager=data_manager),
            'mip': MPRView('mip', data_manager=data_manager),
        }

        self.single_views = {
            'axi': SingleView('axi', data_manager=data_manager),
            'sag': SingleView('sag', data_manager=data_manager),
            'cor': SingleView('cor', data_manager=data_manager),
        }

        logging.debug("[ViewManager] 初始化完成，所有视图连接到DataManager")

    def init_views(self, pos_vox: list):
        """初始化所有视图 - 从DataManager获取数据"""
        if pos_vox is None:
            self.current_pos = [0, 0, 0]
        else:
            self.current_pos = pos_vox

        # 从DataManager获取数据
        data_3d = self.data_manager.data
        mip_image = self.data_manager.get_mip_data()

        # 更新MPR视图
        vz, vy, vx = self.current_pos

        # 轴向视图
        if self.data_manager:
            slice_data = self.data_manager.get_slice_data('axi', vz)
        else:
            slice_data = data_3d[vz, :, :] if data_3d is not None else None
        self.mpr_views['axi'].set_slice(slice_data, 'axi', vz)
        self.single_views['axi'].set_slice(slice_data, 'axi', vz)

        # 矢状视图
        if self.data_manager:
            slice_data = self.data_manager.get_slice_data('sag', vx)
        else:
            slice_data = data_3d[:, :, vx] if data_3d is not None else None
        self.mpr_views['sag'].set_slice(slice_data, 'sag', vx)
        self.single_views['sag'].set_slice(slice_data, 'sag', vx)

        # 冠状视图
        if self.data_manager:
            slice_data = self.data_manager.get_slice_data('cor', vy)
        else:
            slice_data = data_3d[:, vy, :] if data_3d is not None else None
        self.mpr_views['cor'].set_slice(slice_data, 'cor', vy)
        self.single_views['cor'].set_slice(slice_data, 'cor', vy)

        # MIP视图
        if mip_image is not None:
            self.mpr_views['mip'].set_slice(mip_image, 'mip', 0)
        self.update_crosshair(self.current_pos)

        # 设置窗宽窗位显示
        if self.data_manager:
            for view in self.mpr_views.values():
                view.set_window_level(self.data_manager.WW, self.data_manager.WL)
            for view in self.single_views.values():
                view.set_window_level(self.data_manager.WW, self.data_manager.WL)

    def set_window_level_all(self, ww, wl):
        """为所有视图设置窗宽窗位"""
        for view in self.mpr_views.values():
            if ww is not None and wl is not None:
                view.set_window_level(ww, wl)

        for view in self.single_views.values():
            if ww is not None and wl is not None:
                view.set_window_level(ww, wl)

    def update_view_mode(self, mode, show_crosshair=True):
        """切换视图模式"""
        for v in self.single_views.values():
            v.show_crosshair = False

        for v in self.mpr_views.values():
            if v != self.mpr_views["mip"]:
                v.show_crosshair = show_crosshair

    def reset_all_views(self):
        """重置所有视图"""
        for view in self.mpr_views.values():
            view.reset()

        for view in self.single_views.values():
            view.reset()

    def update_crosshair(self, pos_vox):
        """更新十字线位置"""
        for view in self.mpr_views.values():
            if view != self.mpr_views["mip"]:
                view.set_crosshair(pos_vox)

    def update_overlays(self):
        """更新覆盖层（含 MIP）"""
        logging.debug(f"[ViewManager.update_overlays] 更新覆盖层(及mip)")
        masks_2D = self.data_manager.masks_2D
        mask_3D = self.data_manager.mask_3D
        mip_image = self.data_manager.mip_image

        # 更新MIP视图（跳过字符串占位符）
        if mip_image is not None and not isinstance(mip_image, str) and 'mip' in self.mpr_views:
            logging.debug(f"[ViewManager.update_overlays] 更新MIP视图")
            self.mpr_views['mip'].set_slice(mip_image, 'mip')
        else:
            logging.debug(f"[ViewManager.update_overlays] 跳过MIP视图更新")

        # 普通掩码
        for name in ("axi", "sag", "cor"):
            self.mpr_views[name].masks_2D = masks_2D
            self.mpr_views[name].mask_3D = mask_3D
            self.mpr_views[name].update()  # 触发重绘即可

    def update_crosshair_with_slices(self, source_plane, pos_vox):
        """更新十字线并联动更新其他视图的切片"""
        z, y, x = pos_vox

        # 1. 更新所有视图的十字线位置
        self.update_crosshair(pos_vox)

        # 2. 根据源视图更新其他视图的切片索引
        if source_plane == 'axi':
            # 在轴向面拖动：更新矢状面和冠状面的切片索引
            self.update_view_slice('sag', x)  # 矢状面用x坐标作为切片索引
            self.update_view_slice('cor', y)  # 冠状面用y坐标作为切片索引
        elif source_plane == 'sag':
            # 在矢状面拖动：更新轴向面和冠状面的切片索引
            self.update_view_slice('axi', z)  # 轴向面用z坐标作为切片索引
            self.update_view_slice('cor', y)  # 冠状面用y坐标作为切片索引
        elif source_plane == 'cor':
            # 在冠状面拖动：更新轴向面和矢状面的切片索引
            self.update_view_slice('axi', z)  # 轴向面用z坐标作为切片索引
            self.update_view_slice('sag', x)  # 矢状面用x坐标作为切片索引

    def update_view_slice(self, plane, index):
        """更新指定视图的切片索引并重新显示"""
        if plane not in self.mpr_views:
            return

        view = self.mpr_views[plane]
        data = self.data_manager.data_win

        # 确保索引在有效范围内
        if plane == 'axi':
            max_idx = data.shape[0] - 1
        elif plane == 'sag':
            max_idx =  data.shape[2] - 1
        elif plane == 'cor':
            max_idx =  data.shape[1] - 1
        else:
            return

        index = max(0, min(index, max_idx))

        # 只有索引改变时才更新
        if index != view.idx:
            view.idx = index

            # 重新获取切片
            new_slice = get_slice_fast( data, plane, index)

            # 更新视图
            view.set_slice(new_slice, plane, index)
