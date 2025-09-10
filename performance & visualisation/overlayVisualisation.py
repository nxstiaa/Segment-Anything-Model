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


####################### Loading in Image ############################
videoFrame_path = "/vol/bitbucket/nc624/sam2/outputs/videoFrame"
bb_coords_path = "/vol/bitbucket/nc624/echonet/dynamic/ground_truth/bounding_boxes.csv"

#Create saving directory
segmented_mask_dir = "/vol/bitbucket/nc624/sam/segment-anything/outputs/segmentedMasksFrames_overlay"
os.makedirs(segmented_mask_dir, exist_ok=True)
print(f"Created/verified directory: {segmented_mask_dir}")

#going through each bounding box.csv row, 
#get the related image frame from videoFramw_path
df = pd.read_csv(bb_coords_path)

count = 0
target_filename = "0X105B9EF57DE45DCB.avi"

for index, row in df.iterrows():

    filename_avi = row['Filename']
    filename = filename_avi.split(".")[0]
    frame = row['Frame']
    Left_X = row['Left_X']
    Top_Y = row['Top_Y']
    Right_X = row['Right_X']
    Bottom_Y = row['Bottom_Y']

    if filename_avi != target_filename:
        continue
    
    image_filepath = os.path.join(videoFrame_path, filename)
    image_framepath = os.path.join(image_filepath, f"{frame:05d}.jpg")
    if not os.path.exists(image_framepath):
        print(f"Image not found: {image_framepath}")
        continue

    image = cv2.imread(image_framepath) #Load in image and convert it to Numpy array (BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) #Convert color format from BGR to RGB

    #process image and produce an image embedding 
    predictor.set_image(image)

    #Box prompts
    input_box = np.array([row["Left_X"], row["Top_Y"], row["Right_X"], row["Bottom_Y"]], dtype=np.float32)
    
    #Point prompts 
    coordinate_path = "/vol/bitbucket/nc624/echonet/dynamic/ground_truth/groundTruthMask_coordinates.csv"
    coordinate_df = pd.read_csv(coordinate_path)

    #Get all rows for with that filename 
    current_filename = filename_avi
    filename_rows = coordinate_df[
        (coordinate_df["FileName"] == current_filename) & 
        (coordinate_df["Frame"] == frame)
        ]

    if len(filename_rows) >= 3:
        #Randomly select 3 rows from the dataframe
        sampled_rows = filename_rows.sample(n=3, random_state=42)
    else:
        sampled_rows = filename_rows

    #add a positive click 
    points = sampled_rows[['X', 'Y']].values.astype(np.float32)
    # for labels, `1` means positive click and `0` means negative click
    labels = np.ones(len(points), dtype=np.int32)

    #Propagate 
    masks, _, _ = predictor.predict(
        point_coords=points,
        point_labels=labels,        
        box=input_box,
        multimask_output=False,
    )

    ####################### Saving the mask ############################
    # Get the mask from SAM prediction
    mask_array = masks[0]  # Use the first (and only) mask from SAM
    
    # Resize the original image to 112x112 for consistency
    original_frame_resized = cv2.resize(image, (112, 112))

    original_frame_pil = Image.fromarray(original_frame_resized).convert("RGB")
    original_save_path = os.path.join(segmented_mask_dir, f"{filename}_frame{frame}_original.png")
    original_frame_pil.save(original_save_path)
    
    # Ensure mask_array is 2D and resize to match
    if mask_array.ndim > 2:
        mask_array = mask_array.squeeze()  # Remove extra dimensions
    mask_resized = cv2.resize(mask_array.astype(np.uint8), (112, 112), interpolation=cv2.INTER_NEAREST)

    # Create colored mask (red with transparency)
    colored_mask = np.zeros((112, 112, 4), dtype=np.uint8)
    colored_mask[:, :, 0] = 255  # Red channel
    colored_mask[:, :, 3] = mask_resized * 102  # Alpha channel (40% opacity)

    # Convert original frame and mask to PIL 
    original_frame_rgba = Image.fromarray(original_frame_resized).convert("RGBA")
    color_mask = Image.fromarray(colored_mask)

    # Overlay red mask on original frame
    blended = Image.alpha_composite(original_frame_rgba, color_mask)

    # Save the result
    save_path = os.path.join(segmented_mask_dir, f"{filename}_frame{frame}.png")
    blended.save(save_path)
    count += 1
    print(f"Saved mask for {current_filename} at frame {frame}")

print("All masks saved")
print(f"Total masks saved: {count}")
