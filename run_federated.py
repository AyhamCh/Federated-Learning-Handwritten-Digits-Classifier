print("RUN_FEDERATED STARTED")

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

from models.cnn import CNNMnist
from client.trainer import LocalTrainer
from server.server import FedAvgServer
from data.dataset_partition import iid_partition, non_iid_partition


# ================= CONFIG =================
NUM_CLIENTS = 20
CLIENTS_PER_ROUND = 10
ROUNDS = 10
LOCAL_EPOCHS = 5
BATCH_SIZE = 32
DEVICE = "cpu"
# ==========================================


def run_federated(iid=True):
    print("\n===== FEDERATED TRAINING =====")
    print("IID:", iid)

    # Metrics storage
    round_accuracies = []
    round_losses = []
    round_loss_variances = []

    # Dataset partition
    if iid:
        client_dict, trainset, testset = iid_partition(NUM_CLIENTS)
    else:
        client_dict, trainset, testset = non_iid_partition(NUM_CLIENTS)

    test_loader = DataLoader(testset, batch_size=128, shuffle=False)

    # Init global model & server
    global_model = CNNMnist()
    server = FedAvgServer(global_model, device=DEVICE)

    for rnd in range(ROUNDS):
        print(f"\n--- Round {rnd + 1}/{ROUNDS} ---")

        selected_clients = torch.randperm(NUM_CLIENTS)[:CLIENTS_PER_ROUND]

        client_weights = []
        client_sizes = []
        client_losses = []

        for cid in selected_clients:
            trainer = LocalTrainer(
                model=server.global_model,
                trainset=trainset,
                idxs=client_dict[int(cid)],
                device=DEVICE,
                local_epochs=LOCAL_EPOCHS,
                batch_size=BATCH_SIZE
            )

            weights, loss = trainer.train()

            if weights is None:
                continue

            client_weights.append(weights)
            client_sizes.append(len(client_dict[int(cid)]))
            client_losses.append(loss)

            print(f" Client {cid} loss: {loss:.4f}")

        if len(client_weights) == 0:
            print("⚠️ No clients participated this round")
            continue

        # FedAvg aggregation
        server.aggregate(client_weights, client_sizes)

        # Global evaluation
        acc = server.evaluate(test_loader)
        avg_loss = np.mean(client_losses)
        loss_var = np.var(client_losses)

        round_accuracies.append(acc)
        round_losses.append(avg_loss)
        round_loss_variances.append(loss_var)

        print(f" Global Accuracy: {acc:.2f}%")
        print(f" Avg Client Loss: {avg_loss:.4f}")
        print(f" Loss Variance: {loss_var:.6f}")

    print("\nTraining finished.")
    return round_accuracies, round_losses, round_loss_variances


# ================= PLOTTING =================
def plot_results(iid_results, non_iid_results):
    iid_acc, iid_loss, iid_var = iid_results
    non_iid_acc, non_iid_loss, non_iid_var = non_iid_results

    rounds = range(1, len(iid_acc) + 1)

    # Accuracy
    plt.figure()
    plt.plot(rounds, iid_acc, marker="o", label="IID")
    plt.plot(rounds, non_iid_acc, marker="s", label="Non-IID")
    plt.xlabel("Communication Rounds")
    plt.ylabel("Global Accuracy (%)")
    plt.title("Global Accuracy vs Rounds")
    plt.legend()
    plt.grid()
    plt.show()

    # Loss
    plt.figure()
    plt.plot(rounds, iid_loss, marker="o", label="IID")
    plt.plot(rounds, non_iid_loss, marker="s", label="Non-IID")
    plt.xlabel("Communication Rounds")
    plt.ylabel("Average Client Loss")
    plt.title("Training Loss vs Rounds")
    plt.legend()
    plt.grid()
    plt.show()

    # Loss Variance
    plt.figure()
    plt.plot(rounds, iid_var, marker="o", label="IID")
    plt.plot(rounds, non_iid_var, marker="s", label="Non-IID")
    plt.xlabel("Communication Rounds")
    plt.ylabel("Loss Variance Between Clients")
    plt.title("Client Loss Variance")
    plt.legend()
    plt.grid()
    plt.show()


# ================= MAIN =================
if __name__ == "__main__":
    iid_results = run_federated(iid=True)        # Scénario A
    non_iid_results = run_federated(iid=False)   # Scénario B

    plot_results(iid_results, non_iid_results)
