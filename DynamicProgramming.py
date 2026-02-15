import numpy as np
import gymnasium as gym
size = 4
env = gym.make(
    'FrozenLake-v1',
    desc=None,
    map_name=f"{size}x{size}",
    is_slippery=False,
    # success_rate=1.0/3.0,
    reward_schedule=(100.0, -100, -1),
    render_mode="ansi"
)



gamma = 0.99
threshold = 1e-6
nS = env.observation_space.n
nA = env.action_space.n


V = np.zeros(nS)

Q_init = np.ones([nS, nA])/nA

done = False


for i in range(50000):
    delta = 0
    for s in range(nS):
        Vs = 0
        S = env.unwrapped.P[s]
        for a in range(nA):
            p, next_state, reward, is_done = S[a][0]
            pa = Q_init[s,a]

            Vs += pa*p*(reward + (gamma*V[next_state]*(not is_done)))
        delta = max(np.abs(Vs-V[s]),delta)
        V[s] = Vs
    done  = delta<=threshold
    if done:
        break
Q = np.zeros([nS, nA])
for s in range(nS):
    S = env.unwrapped.P[s]
    Vs = []
    for a in range(nA):
            p, next_state, reward, is_done = S[a][0]
            
            Q[s,a] = reward + (gamma * V[next_state]*(not is_done))
 

policy = np.zeros(nS)
for s in range(nS):
     policy[s] = np.argmax(Q[s])


next_state, _ = env.reset()
env.render()
done = False
while not done:
    a = np.argmax(Q[next_state])
    next_state, reward, terminated, truncated, _ = env.step(int(a))

    print(env.render())
    done =  terminated or truncated
