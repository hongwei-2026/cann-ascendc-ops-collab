#!/usr/bin/python3
# -*- coding:utf-8 -*-
import numpy as np
from ml_dtypes import bfloat16

def impl(x, perm, shape, transpose_first):
    """
    ConfusionTransposeD 算子的预期函数实现
    根据 transpose_first 参数决定先进行 transpose 还是先进行 reshape
    """
    if isinstance(perm, np.ndarray):
        perm = perm.tolist()
    if isinstance(shape, np.ndarray):
        shape = shape.tolist()
    if isinstance(transpose_first, np.ndarray):
        transpose_first = transpose_first.item()

    perm = list(perm)
    shape = list(shape)
    transpose_first = bool(transpose_first)

    if not isinstance(x, np.ndarray):
        raise TypeError(f"Input x must be numpy array, got {type(x)}")

    x = np.array(x, copy=True)
    if transpose_first:
        x = np.transpose(x, axes=perm)
        x = np.reshape(x, shape)
    else:
        x = np.reshape(x, shape)
        x = np.transpose(x, axes=perm)
    return x
