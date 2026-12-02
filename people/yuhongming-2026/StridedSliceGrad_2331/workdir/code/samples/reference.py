#!/usr/bin/python3
# -*- coding:utf-8 -*-
"""StridedSliceGrad golden：优先 TF；无 TF 或 TF 拒收时回落 numpy。"""
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.python.ops import array_ops

    if tf.executing_eagerly():
        tf.compat.v1.disable_eager_execution()
    _HAS_TF = True
except Exception:
    _HAS_TF = False
    tf = None
    array_ops = None


def _val(x):
    if isinstance(x, dict) and "value" in x:
        return x["value"]
    return x


def _as_int_list(x):
    if isinstance(x, np.ndarray):
        return [int(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [int(v) for v in x]
    return [int(x)]


def _as_mask(x):
    if isinstance(x, np.ndarray):
        return int(x.item()) if x.size == 1 else int(x.reshape(-1)[0])
    return int(x)


def calc_expect_func(shape, begin, end, strides, dy, output, begin_mask, end_mask, ellipsis_mask, new_axis_mask,
                     shrink_axis_mask):
    x = shape.get("value")
    begin = begin.get("value")
    end = end.get("value")
    strides = strides.get("value")
    dy = dy.get("value")

    x_holder = tf.compat.v1.placeholder(x.dtype, shape=x.shape)
    begin_holder = tf.compat.v1.placeholder(begin.dtype, shape=begin.shape)
    end_holder = tf.compat.v1.placeholder(end.dtype, shape=end.shape)
    strides_holder = tf.compat.v1.placeholder(strides.dtype, shape=strides.shape)
    dy_holder = tf.compat.v1.placeholder(dy.dtype, shape=dy.shape)

    out = array_ops.strided_slice_grad(
        x_holder, begin_holder, end_holder, strides_holder, dy_holder, begin_mask, end_mask, ellipsis_mask,
        new_axis_mask, shrink_axis_mask)

    with tf.compat.v1.Session() as sess:
        res = sess.run(
            out,
            feed_dict={x_holder: x, begin_holder: begin, end_holder: end, strides_holder: strides, dy_holder: dy})
    return [res]


def _numpy_impl(shape, begin, end, strides, dy, begin_mask=0, end_mask=0, ellipsis_mask=0, new_axis_mask=0,
                shrink_axis_mask=0):
    shape = _as_int_list(shape)
    begin = _as_int_list(begin)
    end = _as_int_list(end)
    strides = _as_int_list(strides)
    begin_mask = _as_mask(begin_mask)
    end_mask = _as_mask(end_mask)
    ellipsis_mask = _as_mask(ellipsis_mask)
    new_axis_mask = _as_mask(new_axis_mask)
    shrink_axis_mask = _as_mask(shrink_axis_mask)
    dy_np = np.asarray(dy)

    rank = len(shape)
    num_specs = max(len(begin), len(end), len(strides))
    while len(begin) < num_specs:
        begin.append(0)
    while len(end) < num_specs:
        end.append(0)
    while len(strides) < num_specs:
        strides.append(1)

    ellipsis_bit = -1
    for i in range(32):
        if (ellipsis_mask >> i) & 1:
            if ellipsis_bit >= 0:
                raise ValueError("multiple ellipsis")
            ellipsis_bit = i

    effective = sum(1 for i in range(num_specs) if not ((new_axis_mask >> i) & 1))
    if ellipsis_bit >= 0:
        effective -= 1
    ellipsis_dims = (rank - effective) if ellipsis_bit >= 0 else 0
    if ellipsis_dims < 0:
        raise ValueError("bad ellipsis")

    final_begin = [0] * rank
    final_end = list(shape)
    final_stride = [1] * rank
    is_shrink = [False] * rank

    in_dim = 0
    for spec in range(num_specs):
        if (new_axis_mask >> spec) & 1:
            continue
        if ellipsis_bit >= 0 and spec == ellipsis_bit:
            in_dim += ellipsis_dims
            continue
        if in_dim >= rank:
            raise ValueError("spec overflow")
        b, e, s = begin[spec], end[spec], strides[spec]
        if s == 0:
            raise ValueError("stride 0")
        dim = shape[in_dim]
        if (begin_mask >> spec) & 1:
            b = 0 if s > 0 else dim - 1
        if (end_mask >> spec) & 1:
            e = dim if s > 0 else -1
        if b < 0:
            b += dim
        if not ((end_mask >> spec) & 1) and e < 0:
            e += dim
        if (shrink_axis_mask >> spec) & 1:
            b = max(0, min(b, dim - 1 if dim > 0 else 0))
            final_begin[in_dim] = b
            final_end[in_dim] = b + 1
            final_stride[in_dim] = 1
            is_shrink[in_dim] = True
        else:
            if s > 0:
                b = max(0, min(b, dim))
                e = max(0, min(e, dim))
            else:
                b = max(-1, min(b, dim - 1))
                e = max(-1, min(e, dim - 1))
            final_begin[in_dim] = b
            final_end[in_dim] = e
            final_stride[in_dim] = s
        in_dim += 1

    result = np.zeros(shape, dtype=dy_np.dtype)
    slices = []
    for i in range(rank):
        if is_shrink[i]:
            slices.append(final_begin[i])
        else:
            b = final_begin[i]
            e = final_end[i]
            s = final_stride[i]
            # numpy 对负 stride 的 stop=-1 会得到空切片，需改成 None
            if s < 0 and e < 0:
                e = None
            slices.append(slice(b, e, s))
    # new_axis：dy 可能多出 size=1 维，squeeze 掉再赋值
    dy_use = dy_np
    if new_axis_mask != 0:
        squeeze_axes = []
        # 粗略：把所有长度为 1 且超秩的维挤掉到与非 shrink 维数一致
        target_rank = sum(1 for s in is_shrink if not s)
        while dy_use.ndim > target_rank:
            axis = next((a for a, sz in enumerate(dy_use.shape) if sz == 1), None)
            if axis is None:
                break
            dy_use = np.squeeze(dy_use, axis=axis)
    result[tuple(slices)] = dy_use
    return result


def impl(shape, begin, end, strides, dy, output=None, begin_mask=0, end_mask=0, ellipsis_mask=0, new_axis_mask=0,
         shrink_axis_mask=0):
    shape = _val(shape)
    begin = _val(begin)
    end = _val(end)
    strides = _val(strides)
    dy = _val(dy)
    if _HAS_TF:
        try:
            res = calc_expect_func(
                {"value": shape}, {"value": begin}, {"value": end}, {"value": strides}, {"value": dy}, output,
                int(begin_mask), int(end_mask), int(ellipsis_mask), int(new_axis_mask), int(shrink_axis_mask))
            return res[0]
        except Exception as e:
            import sys
            print(
                "[StridedSliceGrad golden] TF 不适用（%s: %s），回落 numpy"
                % (type(e).__name__, str(e).splitlines()[0][:120]),
                file=sys.stderr)
    return _numpy_impl(
        shape, begin, end, strides, dy, begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask)


if __name__ == "__main__":
    shape1 = [2, 4, 5, 6]
    begin1 = [0, 1, 0, 0]
    end1 = [2, 4, 5, 6]
    strides1 = [1, 1, 1, 1]
    dy1 = np.arange(2 * 3 * 5 * 6).reshape(2, 3, 5, 6).astype(np.float32)
    r_np = _numpy_impl(shape1, begin1, end1, strides1, dy1)
    assert r_np.shape == (2, 4, 5, 6)
    assert np.array_equal(r_np[:, 1:4, :, :], dy1)
    print("numpy reference OK")
