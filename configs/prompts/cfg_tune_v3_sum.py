_base_ = '../cfg_openearthmap_tune.py'
model = dict(name_path='./configs/prompts/cls_oem_v3.txt', template_set='openai', cls_agg='sum')
