import torch
import torch.utils.data as data
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cv2
import tifffile
import warnings
import os
import math
from os.path import join
import networkx as nx
import numpy as np
from colorama import init, Fore  # Added for colored error output

init()
#InsectDataset1 单一的整数标签
#InsectDataset2 多热标签（multi-hot encoding）

class InsectDataset(data.Dataset):
    #图片路径，标签路径，变换，重标记等级，重标记比例
    def __init__(self, image_dir, list_path, input_transform=None, re_level='genus', proportion=1.0):
        super(InsectDataset, self).__init__()

        self.image_dir = image_dir
        self.input_transform = input_transform

        # Exclude species with ID 4 (三带喙)
        # SPECIES_ID_TO_EXCLUDE = 4

        # Read data from file and filter
        class_data = {}
        with open(list_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) < 4:
                    continue

                img_path = parts[0]
                species_id = int(parts[1])
                genus_id = int(parts[2])
                family_id = int(parts[3])

                # Filter out excluded species
                # if species_id == SPECIES_ID_TO_EXCLUDE:
                #     continue

                gender_id = 0
                if len(parts) >= 5:
                    gender_id = int(parts[4])

                if species_id not in class_data:
                    class_data[species_id] = {'paths': [], 'family_id': family_id, 'genus_id': genus_id, 'genders': []}

                class_data[species_id]['paths'].append(img_path)
                class_data[species_id]['genders'].append(gender_id)

        # Print dataset info
        print(f"Dataset Info: {len(class_data.keys())} species remaining (including species 4).")

        # Generate labels
        self.image_filenames = []
        self.labels = []
        self.gender_labels = []

        FAMILY_OFFSET = 5
        SPECIES_OFFSET = 7

        for species_id, data in class_data.items():
            paths = data['paths']
            family_id = data['family_id']
            genus_id = data['genus_id']
            genders = data['genders']

            num_samples = len(paths)
            num_species_labels = int(math.ceil(num_samples * proportion))
            num_genus_labels = num_samples - num_species_labels

            species_target_val = species_id + SPECIES_OFFSET
            genus_target_val = genus_id + FAMILY_OFFSET
            family_target_val = family_id + FAMILY_OFFSET

            full_paths = [join(self.image_dir, p) for p in paths]

            self.image_filenames.extend(full_paths)
            self.labels.extend([species_target_val] * num_species_labels)
            self.gender_labels.extend(genders[:num_species_labels])

            if re_level == 'genus':
                self.labels.extend([genus_target_val] * num_genus_labels)
                self.gender_labels.extend(genders[num_species_labels:])
            elif re_level == 'class':
                self.labels.extend([species_target_val] * num_genus_labels)
                self.gender_labels.extend(genders[num_species_labels:])
            elif re_level == 'family':
                self.labels.extend([family_target_val] * num_genus_labels)
                self.gender_labels.extend(genders[num_species_labels:])
            else:
                print(f'Unrecognized re_level: {re_level}')
                raise ValueError(f'Invalid re_level: {re_level}')

        assert len(self.image_filenames) == len(self.labels) == len(self.gender_labels), \
            "Mismatch in number of samples, labels, or gender labels"

    def __getitem__(self, index):
        imagename = self.image_filenames[index]
        target = self.labels[index] - 1
        gender = self.gender_labels[index]

        try:
            try:
                # Try loading with PIL
                input = Image.open(imagename).convert('RGB')
            except Exception as e:
                print(f"{Fore.RED}PIL 加载失败: {imagename} - {e}. 尝试使用 OpenCV...{Fore.RESET}")
                # Fallback to OpenCV
                img_cv = cv2.imread(imagename, cv2.IMREAD_UNCHANGED)
                if img_cv is None:
                    print(f"{Fore.RED}OpenCV 加载失败: {imagename}. 尝试使用 tifffile...{Fore.RESET}")
                    try:
                        # Try loading with tifffile
                        img_tiff = tifffile.imread(imagename)
                        # Ensure RGB format
                        if img_tiff.ndim == 2:  # Grayscale to RGB
                            img_tiff = np.stack([img_tiff] * 3, axis=-1)
                        elif img_tiff.shape[-1] == 1:  # Single-channel to RGB
                            img_tiff = np.repeat(img_tiff, 3, axis=-1)
                        elif img_tiff.shape[-1] > 3:  # More than 3 channels (e.g., RGBA)
                            img_tiff = img_tiff[..., :3]
                        # Convert to PIL Image
                        input = Image.fromarray(img_tiff.astype(np.uint8))
                    except Exception as e:
                        raise
                else:
                    try:
                        # Convert to RGB and create PIL Image
                        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
                        input = Image.fromarray(img_cv)
                    except Exception as e:
                        print(f"{Fore.RED}OpenCV 转换失败: {imagename} - {e}. 尝试使用 tifffile...{Fore.RESET}")
                        try:
                            # Try loading with tifffile as additional fallback
                            img_tiff = tifffile.imread(imagename)
                            if img_tiff.ndim == 2:  # Grayscale to RGB
                                img_tiff = np.stack([img_tiff] * 3, axis=-1)
                            elif img_tiff.shape[-1] == 1:  # Single-channel to RGB
                                img_tiff = np.repeat(img_tiff, 3, axis=-1)
                            elif img_tiff.shape[-1] > 3:  # More than 3 channels
                                img_tiff = img_tiff[..., :3]
                            input = Image.fromarray(img_tiff.astype(np.uint8))
                        except Exception as e:
                            raise

            if self.input_transform:
                input = self.input_transform(input)

            return input, target, gender

        except Exception as e:
            print(f"{Fore.RED}所有加载和变换尝试失败: {imagename} - {e}. 返回零张量以避免崩溃.{Fore.RESET}")
            return torch.zeros(3, 448, 448), target, gender  # 确保返回占位符

    def __len__(self):
        return len(self.image_filenames)

class InsectDataset2(data.Dataset):
    def __init__(self, image_dir, list_path, input_transform=None, re_level='genus', proportion=1.0):
        super(InsectDataset2, self).__init__()

        self.image_dir = image_dir
        self.input_transform = input_transform

        # Exclude species with ID 4 (三带喙)
        # SPECIES_ID_TO_EXCLUDE = 4

        # Fixed parameters
        FAMILY_OFFSET = 5
        SPECIES_OFFSET = 7

        # Step 1: Build graph from filtered data
        all_edges = set()
        all_class_data = {}

        with open(list_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) < 4:
                    continue

                species_id = int(parts[1])

                # Filter out excluded species
                # if species_id == SPECIES_ID_TO_EXCLUDE:
                #     continue

                img_path = parts[0]
                genus_id = int(parts[2])
                family_id = int(parts[3])

                gender_id = 0
                if len(parts) >= 5:
                    gender_id = int(parts[4])

                # Node values with offset
                species_node = species_id + SPECIES_OFFSET
                genus_node = genus_id + FAMILY_OFFSET
                family_node = family_id

                # Add edges for graph
                all_edges.add((species_node, genus_node))
                all_edges.add((genus_node, family_node))
                all_edges.add((family_node, -1))

                # Store sample info
                if species_id not in all_class_data:
                    all_class_data[species_id] = {
                        'paths': [], 'family_id': family_id, 'genus_id': genus_id, 'genders': []
                    }
                all_class_data[species_id]['paths'].append(img_path)
                all_class_data[species_id]['genders'].append(gender_id)

        # Print dataset info
        print(f"Dataset2 Info: {len(all_class_data.keys())} species remaining for graph construction (including species 4).")

        # Build graph using networkx
        g = nx.DiGraph()
        g.add_edges_from(list(all_edges))
        nodes = sorted(g.nodes())
        nodes_idx = dict(zip(nodes, range(len(nodes))))
        g_t = g.reverse()
        am = nx.to_numpy_matrix(g, nodelist=nodes)
        to_skip = [-1]
        to_eval = [t not in to_skip for t in nodes]
        self.g, self.g_t, self.adj_matrix, self.to_eval, self.nodes_idx = g, g_t, np.array(am), to_eval, nodes_idx
        VEC_LEN = len(nodes)

        # Step 2: Generate multi-hot labels
        self.image_filenames = []
        self.labels = []
        self.gender_labels = []

        for species_id, data in all_class_data.items():
            paths = data['paths']
            genders = data['genders']

            species_node = species_id + SPECIES_OFFSET
            y_ = np.zeros(VEC_LEN)
            try:
                ancestors = list(nx.ancestors(self.g_t, species_node))
                if ancestors:
                    y_[[self.nodes_idx[ancestor] for ancestor in ancestors]] = 1
                y_[self.nodes_idx[species_node]] = 1
            except Exception as e:
                print(f"Error processing species_id {species_id}: {e}")
                continue

            genus_id = data['genus_id']
            genus_node = genus_id + FAMILY_OFFSET
            y_genus_ = np.zeros(VEC_LEN)
            try:
                ancestors = list(nx.ancestors(self.g_t, genus_node))
                if ancestors:
                    y_genus_[[self.nodes_idx[ancestor] for ancestor in ancestors]] = 1
                y_genus_[self.nodes_idx[genus_node]] = 1
            except Exception as e:
                print(f"Error processing genus_id {genus_id}: {e}")
                continue

            num_samples = len(paths)
            num_species_labels = int(math.ceil(num_samples * proportion))
            num_genus_labels = num_samples - num_species_labels
            full_paths = [join(self.image_dir, p) for p in paths]
            self.image_filenames.extend(full_paths)
            self.labels.extend([y_] * num_species_labels)
            self.gender_labels.extend(genders[:num_species_labels])

            if re_level == 'genus':
                self.labels.extend([y_genus_] * num_genus_labels)
                self.gender_labels.extend(genders[num_species_labels:])
            elif re_level == 'class':
                self.labels.extend([y_] * num_genus_labels)
                self.gender_labels.extend(genders[num_species_labels:])
            elif re_level == 'family':
                y_family_ = np.zeros(VEC_LEN)
                try:
                    family_node = data['family_id']
                    ancestors = list(nx.ancestors(self.g_t, family_node))
                    if ancestors:
                        y_family_[[self.nodes_idx[ancestor] for ancestor in ancestors]] = 1
                    y_family_[self.nodes_idx[family_node]] = 1
                    self.labels.extend([y_family_] * num_genus_labels)
                    self.gender_labels.extend(genders[num_species_labels:])
                except Exception as e:
                    print(f"Error processing family_id {family_id}: {e}")
                    continue
            else:
                print(f'Unrecognized re_level: {re_level}')
                raise ValueError(f'Invalid re_level: {re_level}')

        assert len(self.image_filenames) == len(self.labels) == len(self.gender_labels), \
            "Mismatch in number of samples, labels, or gender labels"

    def __getitem__(self, index):
        imagename = self.image_filenames[index]
        target = self.labels[index]
        gender = self.gender_labels[index]

        try:
            try:
                # Try loading with PIL
                input_image = Image.open(imagename).convert('RGB')
            except Exception as e:
                print(f"{Fore.RED}PIL 加载失败: {imagename} - {e}. 尝试使用 OpenCV...{Fore.RESET}")
                # Fallback to OpenCV
                img_cv = cv2.imread(imagename, cv2.IMREAD_UNCHANGED)
                if img_cv is None:
                    print(f"{Fore.RED}OpenCV 加载失败: {imagename}. 尝试使用 tifffile...{Fore.RESET}")
                    try:
                        # Try loading with tifffile
                        img_tiff = tifffile.imread(imagename)
                        # Ensure RGB format
                        if img_tiff.ndim == 2:  # Grayscale to RGB
                            img_tiff = np.stack([img_tiff] * 3, axis=-1)
                        elif img_tiff.shape[-1] == 1:  # Single-channel to RGB
                            img_tiff = np.repeat(img_tiff, 3, axis=-1)
                        elif img_tiff.shape[-1] > 3:  # More than 3 channels (e.g., RGBA)
                            img_tiff = img_tiff[..., :3]
                        # Convert to PIL Image
                        input_image = Image.fromarray(img_tiff.astype(np.uint8))
                    except Exception as e:
                        raise
                else:
                    try:
                        # Convert to RGB and create PIL Image
                        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
                        input_image = Image.fromarray(img_cv)
                    except Exception as e:
                        print(f"{Fore.RED}OpenCV 转换失败: {imagename} - {e}. 尝试使用 tifffile...{Fore.RESET}")
                        try:
                            # Try loading with tifffile as additional fallback
                            img_tiff = tifffile.imread(imagename)
                            if img_tiff.ndim == 2:  # Grayscale to RGB
                                img_tiff = np.stack([img_tiff] * 3, axis=-1)
                            elif img_tiff.shape[-1] == 1:  # Single-channel to RGB
                                img_tiff = np.repeat(img_tiff, 3, axis=-1)
                            elif img_tiff.shape[-1] > 3:  # More than 3 channels
                                img_tiff = img_tiff[..., :3]
                            input_image = Image.fromarray(img_tiff.astype(np.uint8))
                        except Exception as e:
                            raise

            if self.input_transform:
                input_image = self.input_transform(input_image)

            return input_image, target, gender

        except Exception as e:
            print(f"{Fore.RED}所有加载和变换尝试失败: {imagename} - {e}. 返回零张量以避免崩溃.{Fore.RESET}")
            return torch.zeros(3, 448, 448), target, gender  # 确保返回占位符

    def __len__(self):
        return len(self.image_filenames)