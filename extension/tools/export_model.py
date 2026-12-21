#!/usr/bin/env python3
"""
학습한 sklearn 트리 모델 → 확장이 읽는 model.json (snapguard-tree-ensemble/v1).

지원: HistGradientBoostingClassifier(이진), GradientBoostingClassifier(이진), RandomForestClassifier, DecisionTreeClassifier
그 밖의 모델(LightGBM, XGBoost, 신경망 등)은 알려주면 추가한다.

사용 예:
    import joblib, export_model
    model = joblib.load('hgb.joblib')
    export_model.export(model,
        features=['rms', 'rms_surge', 'abs(darkness_deriv)', 'contrast(rms,3,5)'],  # 학습 X 컬럼 순서 그대로
        threshold=0.42,               # 검증 데이터에서 고른 임계값
        name='minjae-hgb-1128',
        out='static/models/model.json',
        meta={'train_videos': 201, 'label': 'is_jumpscare', 'val_f1': 0.47})

features 이름 문법(파생 피처)은 docs/model-contract.md 참고.
"""
import json

import numpy as np


def _hgb(model):
    if getattr(model, 'n_trees_per_iteration_', 1) != 1:
        raise ValueError('이진 분류만 지원')
    if getattr(model, 'is_categorical_', None) is not None and np.any(model.is_categorical_):
        raise ValueError('범주형 피처는 지원하지 않음')
    trees = []
    for it in model._predictors:
        nodes = it[0].nodes
        trees.append(dict(
            feature=nodes['feature_idx'].astype(int).tolist(),
            threshold=nodes['num_threshold'].astype(float).tolist(),
            left=nodes['left'].astype(int).tolist(),
            right=nodes['right'].astype(int).tolist(),
            value=nodes['value'].astype(float).tolist(),
            is_leaf=nodes['is_leaf'].astype(int).tolist(),
            missing_left=nodes['missing_go_to_left'].astype(int).tolist(),
        ))
    baseline = float(np.ravel(model._baseline_prediction)[0])
    return baseline, 'logistic', trees


def _sk_tree(tree, scale, leaf_value):
    t = tree.tree_
    is_leaf = (t.children_left == -1).astype(int)
    return dict(
        feature=np.where(is_leaf, 0, t.feature).astype(int).tolist(),
        # sklearn 트리는 X를 float32로 바꿔 비교한다 → 임계값도 float32로 맞춘다
        threshold=np.where(is_leaf, 0.0, t.threshold.astype(np.float32).astype(np.float64)).tolist(),
        left=np.maximum(t.children_left, 0).astype(int).tolist(),
        right=np.maximum(t.children_right, 0).astype(int).tolist(),
        value=(leaf_value(t.value) * scale).astype(float).tolist(),
        is_leaf=is_leaf.tolist(),
        missing_left=[1] * t.node_count,
    )


def _gb(model):
    if model.n_classes_ != 2:
        raise ValueError('이진 분류만 지원')
    baseline = float(model._raw_predict_init(np.zeros((1, model.n_features_in_)))[0, 0])
    trees = [_sk_tree(e[0], model.learning_rate, lambda v: v[:, 0, 0]) for e in model.estimators_]
    return baseline, 'logistic', trees


def _proba_leaf(v):
    v = v[:, 0, :]
    return v[:, 1] / v.sum(1)


def _forest(model):
    est = getattr(model, 'estimators_', [model])
    if list(model.classes_) != [0, 1]:
        raise ValueError('classes_ 가 [0, 1] 이어야 함')
    trees = [_sk_tree(e, 1.0 / len(est), _proba_leaf) for e in est]
    return 0.0, 'identity', trees


def export(model, features, threshold, name, out, lookahead_ticks=0, meta=None):
    kind = type(model).__name__
    if kind == 'HistGradientBoostingClassifier':
        baseline, link, trees = _hgb(model)
    elif kind == 'GradientBoostingClassifier':
        baseline, link, trees = _gb(model)
    elif kind in ('RandomForestClassifier', 'ExtraTreesClassifier', 'DecisionTreeClassifier'):
        baseline, link, trees = _forest(model)
    else:
        raise ValueError(f'지원하지 않는 모델: {kind}')
    if len(features) != model.n_features_in_:
        raise ValueError(f'features {len(features)}개 != 모델 입력 {model.n_features_in_}개')
    names_in = getattr(model, 'feature_names_in_', None)
    if names_in is not None and list(names_in) != list(features):
        raise ValueError(f'features 순서가 학습 컬럼과 다름: {list(names_in)}')
    doc = dict(format='snapguard-tree-ensemble/v1', name=name, features=list(features), baseline=baseline,
               link=link, threshold=float(threshold), lookahead_ticks=int(lookahead_ticks), trees=trees,
               meta=dict(model=kind, **(meta or {})))
    with open(out, 'w') as f:
        json.dump(doc, f, separators=(',', ':'))
    return doc
