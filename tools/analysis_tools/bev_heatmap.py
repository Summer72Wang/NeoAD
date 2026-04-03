import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from tqdm import tqdm
import argparse
import subprocess

def load_all_bev_features(bev_dir):
    files = sorted([f for f in os.listdir(bev_dir) if f.endswith('.npy')])
    all_feats = []
    for f in files:
        bev = np.load(os.path.join(bev_dir, f))  # (50, 50, 256)
        all_feats.append(bev.reshape(-1, 256))   # (2500, 256)
    return np.concatenate(all_feats, axis=0), files

def apply_pca(all_feats, n_components=3):
    pca = PCA(n_components=n_components)
    pca.fit(all_feats)
    print("[INFO] PCA fitted. Explained variance ratio:", pca.explained_variance_ratio_)
    return pca

def visualize_single_bev(bev, pca, idx, save_dir_rgb, save_dir_heat):
    feat_flat = bev.reshape(-1, 256)
    rgb_flat = pca.transform(feat_flat)  # (2500, 3)
    
    # Normalize each channel to [0, 255]
    rgb_min, rgb_max = rgb_flat.min(0), rgb_flat.max(0)
    rgb_norm = (rgb_flat - rgb_min) / (rgb_max - rgb_min + 1e-6)
    rgb_img = (rgb_norm * 255).astype(np.uint8).reshape(50, 50, 3)
    
    plt.imsave(os.path.join(save_dir_rgb, f'pca_rgb_{idx:04d}.png'), rgb_img)

    # First principal component heatmap
    heatmap = rgb_flat[:, 0].reshape(50, 50)
    plt.figure(figsize=(4, 4))
    plt.imshow(heatmap, cmap='viridis')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir_heat, f'heatmap_{idx:04d}.png'), dpi=150)
    plt.close()

def main(bev_dir):
    os.makedirs('bev_pca_rgb', exist_ok=True)
    os.makedirs('bev_pca_heatmap', exist_ok=True)

    all_feats, files = load_all_bev_features(bev_dir)
    pca = apply_pca(all_feats)

    for idx, f in tqdm(enumerate(files), total=len(files)):
        bev = np.load(os.path.join(bev_dir, f))
        visualize_single_bev(bev, pca, idx, 'bev_pca_rgb', 'bev_pca_heatmap')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bev_dir", type=str, default="bev_features", help="Path to BEV .npy directory")
    args = parser.parse_args()
    main(args.bev_dir)
    print("\nCreating videos from visualizations...")
    subprocess.call("ffmpeg -framerate 3 -pattern_type glob -i 'bev_pca_rgb/pca_rgb_*.png' -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2' -c:v libx264 -pix_fmt yuv420p bev_pca_rgb_video.mp4", shell=True)
    subprocess.call("ffmpeg -framerate 3 -pattern_type glob -i 'bev_pca_heatmap/heatmap_*.png' -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2' -c:v libx264 -pix_fmt yuv420p bev_pca_heatmap_video.mp4", shell=True)
    print("Videos saved to current directory.")