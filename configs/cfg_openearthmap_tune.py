_base_ = './cfg_openearthmap.py'
test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/OpenEarthMap/img_dir/tune',
    seg_map_path='data/OpenEarthMap/ann_dir/tune')))
