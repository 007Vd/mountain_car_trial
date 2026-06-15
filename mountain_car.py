import numpy as np
import pandas as pd
import altair as alt
from tqdm import tqdm
import os
from hashlib import sha256
from itertools import count,product
from typing import Tuple,List

class MountainCar:
    
    def __init__(
            self,
            alpha,
            distance_scaler,
            n,
            protos_per_dim:int =35,
            seed:int =0
            ):
        
        assert 0<alpha<1, f"alpha {alpha} nets to be b/w 0 and 1"

        self.alpha=alpha
        self.seed=seed
        self.distance_scaler=distance_scaler
        self.n=n
        np.random.seed(seed)
        self.actions=[-1,0,1]
        self.gamma=1
        self.epsilon=0.0 #natrual exploration
        self.protos_per_dim=protos_per_dim
        self.vel_min_max=(-0.07,0.07)
        self.pos_min_max=(-1.2,0.5)
        self.protos_points=self.get_proto_points()
        self.n_plot_points=100

        self.initialize()
        if not os.path.exists("data"):
            os.mkdir("data")

    def initialize(self):
        self.w=np.zeros((self.protos_per_dim**2,len(self.actions)))
        self.results=None
        self.est_time_left=None

    def get_proto_points(self) -> np.ndarray:
        proto_vel=np.linspace(*self.vel_min_max,self.protos_per_dim+2)[1:-1]
        proto_pos=np.linspace(*self.pos_min_max,self.protos_per_dim+2)[1:-1]

        return np.array(list(product(proto_vel,proto_pos)))
    
    def get_start_state(self) ->Tuple[float,float]:
        return 0.0,np.random.uniform(-0.6,-0.4)
    
    def select_action(self,vel,pos):
        if np.random.uniform()<self.epsilon:
            return np.random.choice(self.actions)
        else:
            return max(self.actions,key=lambda a:self.q(vel,pos,a))
        
    def next_reward_state(self,vel,pos,a) ->Tuple[float,float,float]:
        vel=vel+0.001*a-0.0025*np.cos(3*pos) #question specifc, not actually imp
        vel=np.clip(vel,*self.vel_min_max)

        pos+=vel
        pos=np.clip(pos,*self.pos_min_max)
        if pos==self.pos_min_max[0]:
            vel=0
        r=-1

        return vel,pos,r
    
    def terminal_condition(self,vel,pos,r) ->bool:
        return pos>=0.5
    
    def rbf_vec(self,vel,pos)-> np.ndarray:
        s=np.array([vel,pos])
        vel_scale=self.vel_min_max[1]-self.vel_min_max[0]
        pos_scale=self.pos_min_max[1]-self.pos_min_max[0]

        dist_components=(s-self.protos_points)/(
            np.array([vel_scale,pos_scale]) * self.distance_scaler
        )
        radial_basis=np.exp(-(dist_components**2).sum(1))

        return radial_basis/radial_basis.sum()
    
    def q(self,vel,pos,a)-> float:
        return self.w[:,a+1].dot(self.rbf_vec(vel,pos))
    
    def play_episode(self) ->Tuple[List]:
        vel,pos=self.get_start_state()
        a=self.select_action(vel,pos)
        states=[(vel,pos)]
        rewards=[]
        actions=[a]
        T=np.inf
        for t in count(0,1):
            if t<T:
                vel,pos,r=self.next_reward_state(vel,pos,a)
                states.append((vel,pos))
                rewards.append(r)
                if self.terminal_condition(vel,pos,r):
                    T=t+1
                    actions.append(None)
                else:
                    a=self.select_action(vel,pos)
                    actions.append(a)
            tau=t-self.n+1
            if tau>=0:
                g=sum([(self.gamma**i)*r  for i,r in enumerate(rewards[tau:])])
                if tau+self.n<T:
                    vel_curr,pos_curr=states[tau+self.n]
                    a_curr=actions[tau+self.n]
                    g+=(self.gamma**self.n)*self.q(vel_curr,pos_curr,a_curr)
                vel_tau,pos_tau=states[tau]
                a_tau=actions[tau]
                qsa_tau=self.q(vel_tau,pos_tau,a_tau)
                self.w[:,a_tau+1]+=(self.alpha*(g-qsa_tau)*self.rbf_vec(vel_tau,pos_tau))

                if tau==T-1:
                    break
        return states,rewards
    

    def run(self,num_episodes)->pd.DataFrame:
        self.initialize()
        results=[]
        for i in tqdm(range(num_episodes)):
            states,rewards=self.play_episode()
            df=pd.DataFrame(states,columns=["vel","pos"]).assign(episode=i)
            results.append(df)
        self.results=pd.concat(results,axis=0)
        self.est_time_left=self.get_est_time_left()
        return self.results
    
    def get_vel_pos_plot_vecs(self) ->Tuple[np.ndarray,np.ndarray]:

        vel_vec = np.linspace(*self.vel_min_max, self.n_plot_points)
        pos_vec = np.linspace(*self.pos_min_max, self.n_plot_points)
        return vel_vec, pos_vec
    
    def get_est_time_left(self) -> pd.DataFrame:
        """Returns a DataFrame with the cost to go for each state. The cost to go is the negative of the
        max-action-value function. That is, it's the estimated 'cost' of the move to be made."""
        vel_vec, pos_vec = self.get_vel_pos_plot_vecs()
        pos_diff = pos_vec[1] - pos_vec[2] - 0.005
        vel_diff = vel_vec[1] - vel_vec[2] - 0.005
        df = (
            pd.DataFrame(list(product(vel_vec, pos_vec)), columns=["vel", "pos"])
            .assign(pos2=lambda df: df["pos"] - pos_diff)
            .assign(vel2=lambda df: df["vel"] - vel_diff)
        )
        df["est_time_left"] = df.apply(
            lambda row: -max([self.q(row.vel, row.pos, a) for a in self.actions]),
            axis=1,
        )
        df["action"] = df.apply(
            lambda row: max(self.actions, key=lambda a: self.q(row.vel, row.pos, a)),
            axis=1,
        )
        return df

    def plot_episode_pos_over_time(
        self, episode: int, height: int = 300, width: int = 450
    ) -> alt.Chart:
        """
        Plots the position of the car over time for a given episode.
        """

        assert self.results is not None, "Must run the TD algorithm first."
        assert episode in self.results["episode"].unique(), "Invalid episode number."

        return self.results.query(f"episode=={episode}").pipe(
            lambda df: alt.Chart(df.reset_index())
            .mark_line()
            .encode(
                x=alt.X("index", title="Time Step"), y=alt.Y("pos", title="Position")
            )
            .properties(width=width, height=height, title=f"Episode {episode}")
        )

    def plot_est_time_left(self, episode_trail_plot: int) -> alt.Chart:
        """
        Plots the estimated time left (the max-action value) for each state in the state space.

        Parameters
        ----------
        episode_trail_plot: The episode to plot the trail of the car over. If None, no trail is plotted. If -1, the
        last episode is plotted.

        """
        assert self.est_time_left is not None, "Must run the TD algorithm first."
        chart = (
            alt.Chart(
                self.est_time_left.assign(
                    est_time_left=lambda df: df["est_time_left"].clip(lower=0.1)
                )
            )
            .mark_rect(shape="square", color="None")
            .encode(
                y=alt.Y(
                    "vel",
                    title="Velocity",
                    scale=alt.Scale(
                        domain=[self.vel_min_max[0] - 0.01, self.vel_min_max[1] + 0.01]
                    ),
                ),
                y2="vel2",
                x=alt.X(
                    "pos",
                    title="Position",
                    scale=alt.Scale(
                        domain=[self.pos_min_max[0] - 0.02, self.pos_min_max[1] + 0.02]
                    ),
                ),
                x2="pos2",
                fill=alt.Color(
                    "est_time_left",
                    title="Estimated Time Left",
                    scale=alt.Scale(scheme="darkmulti", domain=[0, 150], clamp=True),
                ),
            )
            .properties(width=500, height=500, title="Estimated Steps Left")
        )
        if episode_trail_plot is not None:
            if episode_trail_plot == -1:
                episode_trail_plot = self.results["episode"].max()
            trail = (
                self.results.query(f"episode=={episode_trail_plot}")
                .reset_index()
                .pipe(
                    lambda df: alt.Chart(df)
                    .mark_trail(color="red")
                    .encode(
                        x="pos",
                        y="vel",
                        size=alt.Size("index", title="Time Step"),
                        order="index",
                    )
                )
            )
            chart = chart + trail
        return chart

    def plot_steps_per_episode(self, width: int = 450, height: int = 300) -> alt.Chart:
        """
        Plots the number of steps per episode. Since the episode ends when the car reaches the goal, this is a
        measure of the algo's performance as episodes are processed.
        """
        return (
            self.results.groupby("episode")
            .size()
            .to_frame("time_steps")
            .reset_index()
            .pipe(
                lambda df: alt.Chart(df)
                .mark_line()
                .encode(x="episode", y=alt.Y("time_steps", scale=alt.Scale(type="log")))
                .properties(width=width, height=height)
            )
        )