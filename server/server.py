import torch
import copy


class FedAvgServer:
    """
    Federated Averaging Server
    """

    def __init__(self, global_model, device="cpu"):
        self.device = device
        self.global_model = copy.deepcopy(global_model).to(self.device)

    def aggregate(self, client_weights, client_sizes):
        """
        FedAvg aggregation (safe for BatchNorm)
        """
        new_state = {}

        total_samples = sum(client_sizes)

        for key in client_weights[0].keys():
        # If parameter is not float (e.g. num_batches_tracked), just copy
            if not torch.is_floating_point(client_weights[0][key]):
                new_state[key] = client_weights[0][key]
                continue

            new_state[key] = torch.zeros_like(client_weights[0][key])

            for w, size in zip(client_weights, client_sizes):
                new_state[key] += w[key] * (size / total_samples)

        self.global_model.load_state_dict(new_state)

    def get_global_weights(self):
        return self.global_model.state_dict()

    def set_global_weights(self, weights):
        self.global_model.load_state_dict(weights)

    def evaluate(self, test_loader):
        self.global_model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.global_model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)

        return 100.0 * correct / total
