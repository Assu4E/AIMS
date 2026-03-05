import matplotlib.pyplot as plt
import os
import numpy as np

plt.rcParams['font.family'] = 'sans-serif'  # 使用无衬线字体
plt.rcParams['font.sans-serif'] = ['Arial']  # 优先使用 Arial 字体

class TrainingVisualizer:
    """A utility class for real-time visualization of training progress."""

    def __init__(self, save_dir, save_name, dataset, with_gender=False):
        self.save_dir = os.path.join(save_dir, 'plots')
        self.save_name = save_name
        self.dataset = dataset
        self.with_gender = with_gender

        # Create the directory for saving plots
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        # Initialize plots
        self.init_plots()

    def init_plots(self):
        """Initializes all required plots."""
        plt.style.use('ggplot')

        # Create loss plot
        self.fig_loss, self.ax_loss = plt.subplots(figsize=(10, 6))
        self.ax_loss.set_title('Training and Validation Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')

        # Create combined accuracy plots for Training, Validation, and Test
        self.fig_acc_all, (self.ax_train_acc, self.ax_val_acc, self.ax_test_acc) = plt.subplots(3, 1, figsize=(10, 18), sharex=True)
        self.ax_train_acc.set_title('Training Accuracy (Family, Genus, Species, Gender)')
        self.ax_train_acc.set_ylabel('Accuracy (%)')
        self.ax_val_acc.set_title('Validation Accuracy (Family, Genus, Species, Gender)')
        self.ax_val_acc.set_ylabel('Accuracy (%)')
        self.ax_test_acc.set_title('Test Accuracy with Checkpoint (Family, Genus, Species, Gender)')
        self.ax_test_acc.set_xlabel('Epoch')
        self.ax_test_acc.set_ylabel('Accuracy (%)')

    def update_plots(self, history, epoch):
        """Update and save all plots with combined accuracy curves."""
        epochs = history.get('epoch', [])
        if not epochs or len(epochs) < 1:
            print("Warning: Not enough data points for plotting, skipping visualization")
            return

        try:
            # --- Loss Plot ---
            self.ax_loss.clear()
            self.ax_loss.set_title('Training and Validation Loss')
            self.ax_loss.set_xlabel('Epoch')
            self.ax_loss.set_ylabel('Loss')
            self.ax_loss.plot(epochs, history.get('train_loss', []), 'b-', label='Training Loss')
            self.ax_loss.plot(epochs, history.get('val_loss', []), 'r-', label='Validation Loss')
            self.ax_loss.legend()
            self.fig_loss.savefig(os.path.join(self.save_dir, f'{self.save_name}_loss.png'))

            # --- Training Accuracy Plot ---
            self.ax_train_acc.clear()
            self.ax_train_acc.set_title('Training Accuracy')  # 简化标题
            self.ax_train_acc.set_ylabel('Accuracy (%)')
            self.ax_train_acc.plot(epochs, history.get('train_family_acc', []), 'g-', label='Family')
            self.ax_train_acc.plot(epochs, history.get('train_genus_acc', []), 'b-', label='Genus')
            self.ax_train_acc.plot(epochs, history.get('train_species_acc', []), 'r-', label='Species')
            if self.with_gender:
                self.ax_train_acc.plot(epochs, history.get('train_gender_acc', []), 'm-', label='Gender')
            self.ax_train_acc.legend()
            self.ax_train_acc.grid(True)

            # --- Validation Accuracy Plot ---
            self.ax_val_acc.clear()
            self.ax_val_acc.set_title('Validation Accuracy')  # 简化标题
            self.ax_val_acc.set_ylabel('Accuracy (%)')
            self.ax_val_acc.plot(epochs, history.get('val_family_acc', []), 'g-', label='Family')
            self.ax_val_acc.plot(epochs, history.get('val_genus_acc', []), 'b-', label='Genus')
            self.ax_val_acc.plot(epochs, history.get('val_species_acc', []), 'r-', label='Species')
            if self.with_gender:
                self.ax_val_acc.plot(epochs, history.get('val_gender_acc', []), 'm-', label='Gender')
            self.ax_val_acc.legend()
            self.ax_val_acc.grid(True)

            # 设置最后一个子图的x标签
            self.ax_test_acc.set_xlabel('Epoch')

            # 安全的tight_layout替代方案
            try:
                self.fig_acc_all.tight_layout()
            except Exception as e:
                print(f"Warning: tight_layout failed: {e}")
                # 设置更大的子图间距作为备选方案
                self.fig_acc_all.subplots_adjust(hspace=0.4)

            self.fig_acc_all.savefig(os.path.join(self.save_dir, f'{self.save_name}_accuracy_all.png'))

        except Exception as e:
            print(f"Warning: Error during plot update: {e}")
        finally:
            plt.close('all')  # 确保关闭所有图表，防止内存泄漏

    def update_plots_with_final_test(self, history, epoch):
        """Update and save all plots including final test data."""
        self.update_plots(history, epoch)  # First call the base update method

        epochs = history.get('epoch', [])
        if not epochs:
            return

        # Reinitialize plots to avoid overlap
        self.init_plots()

        # --- Loss Plot ---
        self.ax_loss.clear()
        self.ax_loss.set_title('Training, Validation, and Test Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.plot(epochs, history.get('train_loss', []), 'b-', label='Training Loss')
        self.ax_loss.plot(epochs, history.get('val_loss', []), 'r-', label='Validation Loss')
        final_test_loss = history.get('final_test_loss', [])
        if len(final_test_loss) > 0:
            plot_len = min(len(epochs), len(final_test_loss))
            self.ax_loss.plot(epochs[:plot_len], final_test_loss[:plot_len], 'g--', label='Final Test Loss')
        self.ax_loss.legend()
        self.fig_loss.savefig(os.path.join(self.save_dir, f'{self.save_name}_loss.png'))

        # --- Training Accuracy Plot ---
        self.ax_train_acc.clear()
        self.ax_train_acc.set_title('Training Accuracy (Family, Genus, Species, Gender)')
        self.ax_train_acc.set_ylabel('Accuracy (%)')
        self.ax_train_acc.plot(epochs, history.get('train_family_acc', []), 'g-', label='Family Accuracy')
        self.ax_train_acc.plot(epochs, history.get('train_genus_acc', []), 'b-', label='Genus Accuracy')
        self.ax_train_acc.plot(epochs, history.get('train_species_acc', []), 'r-', label='Species Accuracy')
        if self.with_gender:
            self.ax_train_acc.plot(epochs, history.get('train_gender_acc', []), 'm-', label='Gender Accuracy')
        self.ax_train_acc.legend()
        self.ax_train_acc.grid(True)

        # --- Validation Accuracy Plot ---
        self.ax_val_acc.clear()
        self.ax_val_acc.set_title('Validation Accuracy (Family, Genus, Species, Gender)')
        self.ax_val_acc.set_ylabel('Accuracy (%)')
        self.ax_val_acc.plot(epochs, history.get('val_family_acc', []), 'g-', label='Family Accuracy')
        self.ax_val_acc.plot(epochs, history.get('val_genus_acc', []), 'b-', label='Genus Accuracy')
        self.ax_val_acc.plot(epochs, history.get('val_species_acc', []), 'r-', label='Species Accuracy')
        if self.with_gender:
            self.ax_val_acc.plot(epochs, history.get('val_gender_acc', []), 'm-', label='Gender Accuracy')
        self.ax_val_acc.legend()
        self.ax_val_acc.grid(True)

        # --- Test Accuracy Plot ---
        self.ax_test_acc.clear()
        self.ax_test_acc.set_title('Test Accuracy with Checkpoint (Family, Genus, Species, Gender)')
        self.ax_test_acc.set_xlabel('Epoch')
        self.ax_test_acc.set_ylabel('Accuracy (%)')
        final_test_family_acc = history.get('final_test_family_acc', [])
        if len(final_test_family_acc) > 0:
            plot_len = min(len(epochs), len(final_test_family_acc))
            self.ax_test_acc.plot(epochs[:plot_len], final_test_family_acc[:plot_len], 'g--', label='Family Accuracy')
        final_test_genus_acc = history.get('final_test_genus_acc', [])
        if len(final_test_genus_acc) > 0:
            plot_len = min(len(epochs), len(final_test_genus_acc))
            self.ax_test_acc.plot(epochs[:plot_len], final_test_genus_acc[:plot_len], 'b--', label='Genus Accuracy')
        final_test_species_acc = history.get('final_test_species_acc', [])
        if len(final_test_species_acc) > 0:
            plot_len = min(len(epochs), len(final_test_species_acc))
            self.ax_test_acc.plot(epochs[:plot_len], final_test_species_acc[:plot_len], 'r--', label='Species Accuracy')
        if self.with_gender:
            final_test_gender_acc = history.get('final_test_gender_acc', [])
            if len(final_test_gender_acc) > 0:
                plot_len = min(len(epochs), len(final_test_gender_acc))
                self.ax_test_acc.plot(epochs[:plot_len], final_test_gender_acc[:plot_len], 'm--', label='Gender Accuracy')
        self.ax_test_acc.legend()
        self.ax_test_acc.grid(True)

        # Save combined accuracy plot
        self.fig_acc_all.tight_layout()
        self.fig_acc_all.savefig(os.path.join(self.save_dir, f'{self.save_name}_accuracy_all.png'))

        plt.close('all')