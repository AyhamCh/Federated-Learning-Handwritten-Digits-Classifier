import matplotlib.pyplot as plt

rounds = range(1, len(iid_acc) + 1)

plt.figure()
plt.plot(rounds, iid_acc, label="IID")
plt.plot(rounds, non_iid_acc, label="Non-IID")
plt.xlabel("Rounds")
plt.ylabel("Accuracy (%)")
plt.title("Global Accuracy vs Communication Rounds")
plt.legend()
plt.grid()
plt.show()


plt.figure()
plt.plot(rounds, iid_loss, label="IID")
plt.plot(rounds, non_iid_loss, label="Non-IID")
plt.xlabel("Rounds")
plt.ylabel("Loss")
plt.title("Global Training Loss")
plt.legend()
plt.grid()
plt.show()
