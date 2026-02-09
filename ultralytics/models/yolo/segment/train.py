# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from copy import copy
from pathlib import Path
from typing import Dict, Optional, Union
import time

from ultralytics.models import yolo
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import DEFAULT_CFG, RANK, LOGGER
from ultralytics.utils.plotting import plot_results


class SegmentationTrainer(yolo.detect.DetectionTrainer):
    """
    扩展DetectionTrainer类的分割模型训练器，增加每个epoch损失保存功能（包含平均损失）
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: Optional[Dict] = None, _callbacks=None):
        if overrides is None:
            overrides = {}
        overrides["task"] = "segment"
        super().__init__(cfg, overrides, _callbacks)
        self.epochs_dir = self.save_dir / "epochs"
        if RANK in {-1, 0}:
            self.epochs_dir.mkdir(parents=True, exist_ok=True)
            LOGGER.info(f"已创建每个epoch的损失文件保存目录: {self.epochs_dir}")

    def get_model(
            self, cfg: Optional[Union[Dict, str]] = None, weights: Optional[Union[str, Path]] = None,
            verbose: bool = True
    ):
        model = SegmentationModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "seg_loss", "cls_loss", "dfl_loss"
        return yolo.segment.SegmentationValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def plot_metrics(self):
        plot_results(file=self.csv, segment=True, on_plot=self.on_plot)

    def save_metrics(self, metrics):
        if RANK in {-1, 0}:
            # LOGGER.info(f"current metrics content: {metrics}")
            pass

        super().save_metrics(metrics)

        if RANK in {-1, 0}:
            try:
                if not hasattr(self, 'epoch'):
                    LOGGER.warning("self.epoch not define，can not save epoch loss file")
                    return

                loss_keys = [f"train/{k}" for k in self.loss_names]
                missing_keys = [k for k in loss_keys if k not in metrics]
                if missing_keys:
                    LOGGER.warning(f"metrics中缺少损失键: {missing_keys}")
                    loss_keys = [k for k in loss_keys if k in metrics]
                    if not loss_keys:
                        LOGGER.error("没有可用的损失键，无法保存损失文件")
                        return

                loss_vals = [metrics[k] for k in loss_keys]
                avg_loss = sum(loss_vals) / len(loss_vals)

                header_keys = [k.replace("train/", "") for k in loss_keys]
                header_keys.append("avg_loss")

                loss_vals.append(avg_loss)

                # write CSV
                epoch_csv = self.epochs_dir / f"epoch_{self.epoch + 1}_loss.csv"
                with open(epoch_csv, "w", encoding="utf-8") as f:
                    f.write("epoch," + ",".join(header_keys) + "\n")
                    f.write(f"{self.epoch + 1}," + ",".join(map(str, loss_vals)) + "\n")

                # LOGGER.info(f"成功保存epoch {self.epoch + 1}的损失文件（含平均损失）至: {epoch_csv}")

            except Exception as e:
                LOGGER.error(f"保存epoch损失文件失败: {str(e)}", exc_info=True)
