export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT=https://hf-mirror.com
python main.py --cfg cfgs/imagenet.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth

# python main_image.py --cfg cfgs/cotta0.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta1.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta2.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta3.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta4.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta5.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta6.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta7.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta8.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth
# python main_image.py --cfg cfgs/cotta9.yaml cfgs/ours.yaml --train_info train_info_imagenet.pth

