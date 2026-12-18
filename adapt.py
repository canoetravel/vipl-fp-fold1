"""Use original __init__, optimization loop and test forward. Only replace integration points."""
from pathlib import Path
src=Path('neural_methods/trainer/FactorizePhysTrainer.py').read_text()
def change(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
change("from evaluation.metrics import calculate_metrics","")
change("from neural_methods.model.FactorizePhys.FactorizePhysBig import FactorizePhysBig","")
change("from neural_methods.trainer.BaseTrainer import BaseTrainer","BaseTrainer = object")
change("from tqdm import tqdm","from functools import partial\nfrom tqdm import tqdm as progress\ntqdm = partial(progress, disable=True)")
change('for epoch in range(self.max_epoch_num):','for epoch in range(self.start_epoch,self.max_epoch_num):')
change('self.save_model(epoch)','self.on_epoch(epoch+1, float(np.mean(train_loss)), data_loader)')
change('self.optimizer.step()', 'self.check_step(epoch+1,idx+1,loss.item())\n                self.optimizer.step()')
# Current in-memory state is the checkpoint just saved. Avoid upstream final-epoch-only reload.
src=src[:src.index('        if self.config.TOOLBOX_MODE == "only_test":',src.index('    def test('))]+src[src.index('        self.model = self.model.to(self.device)',src.index('    def test(')):]
src=src[:src.index('        calculate_metrics(predictions, labels, self.config)')]+'        return predictions, labels\n'
# Restrict this adapter to the standard model.
change('model_type == "big"', 'False')
Path('trainer_vipl.py').write_text(src)
