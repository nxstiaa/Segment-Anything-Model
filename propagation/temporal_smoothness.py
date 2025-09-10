import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
import pandas as pd
import torch
import torchvision
import urllib.request
import os
import sys
from PIL import Image
from tqdm import tqdm
from segment_anything import sam_model_registry, SamPredictor

####################### SET UP ###########################
print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("CUDA is available:", torch.cuda.is_available())

url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
urllib.request.urlretrieve(url, "sam_vit_h_4b8939.pth")

############## Mask Point Visualising Functions #####################
def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   
    
def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2))    


####################### Loading in SAM Model ############################
#sys.path.append("..") #uncomment if i am in a subdirectory

sam_checkpoint = "sam_vit_h_4b8939.pth"
model_type = "vit_h"

# Check if CUDA is available and working properly
if torch.cuda.is_available():
    try:
        # Test CUDA initialization
        torch.cuda.init()
        device = "cuda"
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"CUDA initialization failed: {e}")
        print("Falling back to CPU")
        device = "cpu"
else:
    print("CUDA not available, using CPU")
    device = "cpu"

sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
print(f"Model loaded on device: {device}")

predictor = SamPredictor(sam)


import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
import pandas as pd
import os
from tqdm import tqdm
from segment_anything import sam_model_registry, SamPredictor

####################### SET UP ###########################
print("PyTorch version:", torch.__version__)
print("Torchvision version:", torch.__version__)
print("CUDA is available:", torch.cuda.is_available())

####################### LOAD SAM MODEL ############################
sam_checkpoint = "sam_vit_h_4b8939.pth"
model_type = "vit_h"

device = "cuda" if torch.cuda.is_available() else "cpu"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor = SamPredictor(sam)
print(f"Model loaded on device: {device}")

####################### PATHS ############################
videoFrame_path = "/vol/bitbucket/nc624/sam2/outputs/videoFrame"
bb_coords_path = "/vol/bitbucket/nc624/echonet/dynamic/ground_truth/bounding_boxes.csv"
coordinate_path = "/vol/bitbucket/nc624/echonet/dynamic/ground_truth/groundTruthMask_coordinates.csv"
results_dir = "/vol/bitbucket/nc624/sam/segment-anything/outputs/segmentedMasksFrames_TemporalSmoothnessEntireVideo"
os.makedirs(results_dir, exist_ok=True)

bb_df = pd.read_csv(bb_coords_path)
coord_df = pd.read_csv(coordinate_path)

####################### PROCESS VIDEOS #########################
videos = bb_df['Filename'].unique()[:15]

for vid in videos:
    video_rows = bb_df[bb_df['Filename'] == vid].sort_values('Frame')
    ed_frame = video_rows['Frame'].min()  # first annotated frame
    es_frame = video_rows['Frame'].max()  # last annotated frame
    filename_avi = vid
    filename = filename_avi.split(".")[0]
    image_dir = os.path.join(videoFrame_path, filename)

    # Determine the actual last frame of the video folder
    all_frame_files = sorted([f for f in os.listdir(image_dir) if f.endswith(".jpg")])
    last_frame_file = all_frame_files[-1]
    last_frame_idx = int(last_frame_file.split('.')[0])

    mask_areas = {}

    print(f"Processing video: {vid}, frames {ed_frame} to {last_frame_idx}")

    # --- Load ED frame and set predictor ---
    ed_image_path = os.path.join(image_dir, f"{ed_frame:05d}.jpg")
    ed_image = cv2.cvtColor(cv2.imread(ed_image_path), cv2.COLOR_BGR2RGB)
    predictor.set_image(ed_image)

    # ED box
    ed_box_row = video_rows[video_rows['Frame'] == ed_frame]
    ED_box = np.array([
        ed_box_row['Left_X'].values[0],
        ed_box_row['Top_Y'].values[0],
        ed_box_row['Right_X'].values[0],
        ed_box_row['Bottom_Y'].values[0]
    ], dtype=np.float32)

    # ED points
    pts_rows = coord_df[(coord_df['FileName'] == filename_avi) & (coord_df['Frame'] == ed_frame)]
    if len(pts_rows) >= 3:
        sampled_rows = pts_rows.sample(n=3, random_state=42)
    else:
        sampled_rows = pts_rows
    ed_points = sampled_rows[['X', 'Y']].values.astype(np.float32)
    ed_labels = np.ones(len(ed_points), dtype=np.int32)

    # --- Predict ED mask ---
    masks, _, _ = predictor.predict(
        point_coords=ed_points,
        point_labels=ed_labels,
        box=ED_box,
        multimask_output=False
    )
    mask_areas[ed_frame] = masks[0].astype(np.uint8).sum()

    # --- Loop over remaining frames to last frame ---
    for frame_idx in tqdm(range(ed_frame + 1, last_frame_idx + 1), desc=f"{filename} frames"):
        frame_path = os.path.join(image_dir, f"{frame_idx:05d}.jpg")
        if not os.path.exists(frame_path):
            print(f"Frame not found: {frame_path}")
            continue

        image = cv2.cvtColor(cv2.imread(frame_path), cv2.COLOR_BGR2RGB)
        predictor.set_image(image)

        # ES frame gets points
        if frame_idx == es_frame:
            pts_rows = coord_df[(coord_df['FileName'] == filename_avi) & (coord_df['Frame'] == es_frame)]
            if len(pts_rows) >= 3:
                sampled_rows = pts_rows.sample(n=3, random_state=42)
            else:
                sampled_rows = pts_rows
            points = sampled_rows[['X', 'Y']].values.astype(np.float32)
            labels = np.ones(len(points), dtype=np.int32)
        else:
            points = None
            labels = None

        # Use ED box for intermediate frames
        masks, _, _ = predictor.predict(
            point_coords=points,
            point_labels=labels,
            box=ED_box,
            multimask_output=False
        )
        mask_areas[frame_idx] = masks[0].astype(np.uint8).sum()

        if device == "cuda":
            torch.cuda.empty_cache()

    # --- Save mask areas ---
    area_df = pd.DataFrame({
        "Frame": list(mask_areas.keys()),
        "MaskArea": list(mask_areas.values())
    })
    area_csv_path = os.path.join(results_dir, f"{filename}_mask_area.csv")
    area_df.to_csv(area_csv_path, index=False)

    # Plot
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10,6))
    plt.plot(area_df['Frame'], area_df['MaskArea'], marker='o')
    plt.title(f"Mask Area Over Time - {filename}")
    plt.xlabel("Frame")
    plt.ylabel("Mask Area (pixels)")
    plt.grid(True)
    plot_path = os.path.join(results_dir, f"{filename}_mask_area_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Finished video {vid}, area CSV and plot generated.")