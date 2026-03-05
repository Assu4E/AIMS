import numpy as np
import torch
from torch.autograd import Variable
import torch.nn as nn
import random
import networkx as nx




trees_Insect = [
    # format: [species_id (1-based), genus_id (1-based), family_id (1-based)]
    [1, 1, 1],
    [2, 1, 1],
    [5, 3, 1],
    [6, 4, 1],
    [3, 2, 1],
    [4, 2, 1],
    [7, 5, 2]
]


trees_family_to_order_Insect = [
    [1, 1],
    [2, 1],
    [3, 1],
    [4, 1],
    [5, 2]
]

#生成多热标签
def get_order_family_target(targets, device, dataset):
    order_target_list = []
    family_target_list = []
    target_list_sig = []

    # Build a mapping from species_id -> (genus_id, family_id) for robust lookup
    species_lookup = {int(path[0]): (int(path[1]), int(path[2])) for path in trees_Insect}

    for i in range(targets.size(0)):
        target_val = int(targets[i].item()) if torch.is_tensor(targets[i]) else int(targets[i])
        if dataset == 'Insect':
            # Correct Hierarchy:
            # Top-level (Family, 2 classes) -> maps to 'order_target_list' for classifier_1
            # Mid-level (Genus, 5 classes)  -> maps to 'family_target_list' for classifier_2

            if 4 < target_val < 7:  # Coarse label is a Family (value 5 or 6) after dataset label -1
                # target_val 5 -> family_id 1 (0-based: 0)
                # target_val 6 -> family_id 2 (0-based: 1)
                top_level_family_id = target_val - 5

                order_target_list.append(top_level_family_id)
                family_target_list.append(-1)  # Mid-level is unknown

            elif target_val > 6:  # Fine-grained label is a Species (value >= 7)
                # Recover the original 1-based species_id.
                # In dataset labels we used: final_target = species_id + SPECIES_OFFSET - 1
                # Where SPECIES_OFFSET == 7, so final_target = species_id + 6
                # Thus species_id = target_val - 6
                species_id_1based = target_val - 6

                # Robust lookup (do not rely on list order)
                if species_id_1based not in species_lookup:
                    # If missing, fall back to safe defaults
                    order_target_list.append(-1)
                    family_target_list.append(-1)
                else:
                    genus_id_1based, family_id_1based = species_lookup[species_id_1based]

                    # Convert to 0-based labels for the model
                    # Top-level (Family): ID 1 -> 0, ID 2 -> 1.
                    order_target_list.append(family_id_1based - 1)

                    # Mid-level (Genus): ID 1->0, 2->1, 3->2, 4->3, 5->4.
                    family_target_list.append(genus_id_1based - 1)

            else:  # Handle any other unexpected label values
                order_target_list.append(-1)
                family_target_list.append(-1)

        target_list_sig.append(target_val)

    # Convert lists to tensors
    order_targets = torch.tensor(order_target_list, device=device, dtype=torch.long)
    family_targets = torch.tensor(family_target_list, device=device, dtype=torch.long)
    target_list_sig = torch.tensor(target_list_sig, device=device, dtype=torch.long)

    # Critical check
    if order_targets.shape[0] != targets.shape[0]:
        print("\n\nCRITICAL ERROR: Label generation mismatch!\n\n")
        import sys
        sys.exit(1)

    return order_targets, family_targets, target_list_sig


def cosine_anneal_schedule(t, nb_epoch, lr):
    cos_inner = np.pi * (t % (nb_epoch))
    cos_inner /= (nb_epoch)
    cos_out = np.cos(cos_inner) + 1

    return float(lr / 2 * cos_out)


def jigsaw_generator(images, n):
    l = []
    for a in range(n):
        for b in range(n):
            l.append([a, b])
    block_size = 448 // n
    rounds = n ** 2
    random.shuffle(l)
    jigsaws = images.clone()
    for i in range(rounds):
        x, y = l[i]
        temp = jigsaws[..., 0:block_size, 0:block_size].clone()
        jigsaws[..., 0:block_size, 0:block_size] = jigsaws[..., x * block_size:(x + 1) * block_size,
                                                y * block_size:(y + 1) * block_size].clone()
        jigsaws[..., x * block_size:(x + 1) * block_size, y * block_size:(y + 1) * block_size] = temp

    return jigsaws