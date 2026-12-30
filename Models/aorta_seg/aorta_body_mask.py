import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import opening, disk, flood


def _otsu(img_gray, th_begin, th_end):
    max_g = 0
    suitable_th = 0
    for threshold in range(th_begin, th_end):
        bin_img = img_gray > threshold
        bin_img_inv = img_gray <= threshold
        fore_pix = np.sum(bin_img)
        back_pix = np.sum(bin_img_inv)
        if 0 == fore_pix:
            break
        if 0 == back_pix:
            continue
        w0 = float(fore_pix) / img_gray.size
        u0 = float(np.sum(img_gray * bin_img)) / fore_pix
        w1 = float(back_pix) / img_gray.size
        u1 = float(np.sum(img_gray * bin_img_inv)) / back_pix
        g = w0 * w1 * (u0 - u1) * (u0 - u1)
        if g > max_g:
            max_g = g
            suitable_th = threshold
    return suitable_th


def _keep_large_area(img, top_n_large):
    post_img = np.zeros(img.shape)
    img = img.astype(np.uint8)
    connect_regions = label(img, connectivity=1, background=0)
    props = regionprops(connect_regions)
    regions_area = []
    if len(props) > top_n_large:
        for n in range(len(props)):
            regions_area.append(props[n].area)
        index = np.argsort(np.array(regions_area))
        index = np.flip(index)
        for i in range(top_n_large):
            index_one = index[i]
            filled_value = props[index_one].label
            post_img[connect_regions == filled_value] = 1
    else:
        post_img = img
    return post_img


def extract_body_mask(ct_data, thrd_range=(-500, -100), progress_callback=None):
    """
    从CT数据中提取身体掩膜(BodyMask)
    :param ct_data: (Z, Y, X) HU值numpy数组
    :param thrd_range: OTSU阈值搜索范围
    :param progress_callback: callable(current, total)，每处理一层回调一次
    :return: (Z, Y, X) uint8 body mask (0=背景, 1=身体)
    """
    body_mask = np.zeros(ct_data.shape, dtype=np.uint8)
    opening_kernel = disk(2)
    total_slices = ct_data.shape[0]

    for s in range(total_slices):
        slice_data = ct_data[s].copy()

        fg = np.zeros(slice_data.shape)
        fg[slice_data != 0] = 1

        th = _otsu(slice_data, thrd_range[0], thrd_range[1])

        slice_data[slice_data > th] = 1
        slice_data[slice_data <= th] = 0
        slice_data = slice_data.astype(np.uint8) * fg

        slice_data = _keep_large_area(slice_data, 1).astype(np.uint8)

        slice_data = opening(slice_data, opening_kernel)

        slice_data = _keep_large_area(slice_data, 1).astype(np.uint8)

        mask1 = np.zeros(slice_data.shape)
        mask2 = np.zeros(slice_data.shape)
        mask3 = np.zeros(slice_data.shape)
        mask4 = np.zeros(slice_data.shape)

        if slice_data[0, 0] == 0:
            mask1 = flood(slice_data, (0, 0))
        if slice_data[0, slice_data.shape[1] - 1] == 0:
            mask2 = flood(slice_data, (0, slice_data.shape[1] - 1))
        if slice_data[slice_data.shape[0] - 1, 0] == 0:
            mask3 = flood(slice_data, (slice_data.shape[0] - 1, 0))
        if slice_data[slice_data.shape[0] - 1, slice_data.shape[1] - 1] == 0:
            mask4 = flood(slice_data, (slice_data.shape[0] - 1, slice_data.shape[1] - 1))

        mask_ = mask1 + mask2 + mask3 + mask4
        mask_[mask_ >= 1] = 1

        body_mask[s, :, :] = 1 - mask_

        if progress_callback is not None:
            progress_callback(s + 1, total_slices)

    return body_mask
