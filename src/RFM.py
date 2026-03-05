import torch.nn as nn
import torch
import torch.nn.functional as F


class BasicConv(nn.Module):

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size,
                              stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5,
                                 momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class HybridGatedModel(nn.Module):

    def __init__(self, feature_extractor, feat_channels, feature_size, dataset):
        super(HybridGatedModel, self).__init__()

        self.features = feature_extractor
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.relu = nn.ReLU()

        self.num_ftrs = int(feat_channels)


        self.conv_block1 = nn.Sequential(
            BasicConv(self.num_ftrs, feature_size, kernel_size=1, stride=1, padding=0, relu=True),
            BasicConv(feature_size, self.num_ftrs, kernel_size=3, stride=1, padding=1, relu=True)
        )
        self.conv_block2 = nn.Sequential(
            BasicConv(self.num_ftrs, feature_size, kernel_size=1, stride=1, padding=0, relu=True),
            BasicConv(feature_size, self.num_ftrs, kernel_size=3, stride=1, padding=1, relu=True)
        )
        self.conv_block3 = nn.Sequential(
            BasicConv(self.num_ftrs, feature_size, kernel_size=1, stride=1, padding=0, relu=True),
            BasicConv(feature_size, self.num_ftrs, kernel_size=3, stride=1, padding=1, relu=True)
        )
        self.fc1 = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs), nn.Linear(self.num_ftrs, 512), nn.ELU(inplace=True)
        )
        self.fc2 = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs), nn.Linear(self.num_ftrs, 512), nn.ELU(inplace=True)
        )
        self.fc3 = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs), nn.Linear(self.num_ftrs, 512), nn.ELU(inplace=True)
        )


        if dataset == 'Insect':
            self.classifier_1 = nn.Sequential(nn.Linear(512, 2), nn.Sigmoid())
            self.classifier_2 = nn.Sequential(nn.Linear(512, 5), nn.Sigmoid())
            self.classifier_3 = nn.Sequential(nn.Linear(512, 7), nn.Sigmoid())
            self.classifier_3_1 = nn.Sequential(nn.Linear(512, 7))
        else:
            pass

        self.gender_branch = nn.Sequential(
            nn.BatchNorm1d(self.num_ftrs),
            nn.Linear(self.num_ftrs, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.gender_classifier = nn.Linear(512, 2)

    def forward(self, x):

        x = self.features(x)
        x_global_map = x
        x_global_vec = self.pooling(x).view(x.size(0), -1)


        x_order = self.conv_block1(x_global_map)
        x_family = self.conv_block2(x_global_map)
        x_species = self.conv_block3(x_global_map)

        x_order_fc = self.fc1(self.pooling(x_order).view(x_order.size(0), -1))
        x_family_fc = self.fc2(self.pooling(x_family).view(x_family.size(0), -1))
        x_species_fc = self.fc3(self.pooling(x_species).view(x_species.size(0), -1))

        y_order_sig = self.classifier_1(self.relu(x_order_fc))
        # y_family_sig = self.classifier_2(self.relu(x_family_fc))
        # species_feat_fused = self.relu(x_species_fc)
        y_family_sig = self.classifier_2(self.relu(x_order_fc+x_family_fc))
        species_feat_fused = self.relu(x_order_fc+x_family_fc+x_species_fc)
        y_species_sig = self.classifier_3(species_feat_fused)
        y_species_sof = self.classifier_3_1(species_feat_fused)

        gender_features = self.gender_branch(x_global_vec)
        y_gender = self.gender_classifier(gender_features)

        dummy_aux_order = torch.zeros_like(y_order_sig)
        dummy_aux_family = torch.zeros_like(y_family_sig)

        return y_order_sig, y_family_sig, y_species_sof, y_species_sig, dummy_aux_order, dummy_aux_family, y_gender