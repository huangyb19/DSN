import numpy as np


def sine_signal(num_sample, num_period):
    x_data = np.linspace(0, num_period-1, num_sample)
    return np.sin(x_data * 2 * np.pi)


def sigmoid_signal(num_sample, shifts):
    x_data = np.linspace(-10 + shifts, 10 + shifts, num_sample)
    return 1 / (1 + np.exp(-x_data))


def step_signal(num_sample, on_time):
    data = np.zeros(num_sample)
    data[on_time:] = 1.
    return data


def poisson_signal(num_sample, on_prob):
    data = np.zeros(num_sample)
    mask = np.random.random(num_sample)
    data[mask > on_prob] = 1.
    return data


def subdivide(signal, signal_train: list, signal_test: list, index, random_index):
    if index % 10 == 0:
        random_index = np.random.randint(index, index + 10)
    if index == random_index:
        signal_test.append(signal)
    else:
        signal_train.append(signal)
    index += 1
    return index, random_index


def generate_signal(timestep):
    signal_train = []
    signal_test = []
    index = 0
    random_index = 0
    # sine signal
    for amplitude in np.linspace(-2, 3, 5):
        for frequency in np.linspace(5, 15, 5):
            for base in np.linspace(-2, 3, 8):
                signal = sine_signal(timestep, frequency) * amplitude + base
                index, random_index = subdivide(signal, signal_train, signal_test, index, random_index)
    # sigmoid signal
    for amplitude in np.linspace(-2, 5, 10):
        for shifts in np.linspace(-10, 10, 20):
            signal = sigmoid_signal(timestep, shifts) * amplitude
            index, random_index = subdivide(signal, signal_train, signal_test, index, random_index)
    # step signal
    for amplitude in np.linspace(-2, 5, 10):
        for on_time in np.linspace(0, timestep, 20):
            signal = step_signal(timestep, int(on_time)) * amplitude
            index, random_index = subdivide(signal, signal_train, signal_test, index, random_index)
    # poisson signal
    for on_prob in np.linspace(0.3, 1, 5):
        for amplitude in np.linspace(-1, 5, 5):
            for _ in range(8):
                signal = poisson_signal(timestep, on_prob) * amplitude
                index, random_index = subdivide(signal, signal_train, signal_test, index, random_index)

    return signal_train, signal_test
