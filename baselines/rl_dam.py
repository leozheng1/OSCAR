# coding=utf-8
import math
import numpy as np
import tensorflow as tf
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
__all__ = [tf]
import tflearn
import copy

ENTROPY_EPS = 1e-6
EPSILON = 0.1
#S_INFO = 4
leaky = 0.2
ACTION_EPS = 1e-4
REWARD_INTERVAL = 100
NSTEP = 8
Q_LEN = 3
class Agent(object):
    def __init__(self, sess, s_dim, a_dim, a_lr, c_lr, default_action,
                 action_list, name, id, gamma = 0.9, lamda = 0.8, beta = 2.0):
        self.name = name
        self.id = id
        self.sess = sess
        self.gamma = gamma
        self.lamda = lamda
        self.beta = beta
        self.s_dim = s_dim
        self.action_list = action_list
        self.a_dim = a_dim
        self.actor = ActorNetwork(sess,
                                  state_dim=self.s_dim,
                                  action_dim=self.a_dim,
                                  learning_rate=a_lr,
                                  name=name,
                                  entropy_weight=self.beta)
        self.critic = CriticNetwork(sess,
                                   state_dim=self.s_dim,
                                   learning_rate=c_lr,
                                    name=name)
        self.default_action = default_action
        self.cur_action = default_action
        self.lst_action = default_action
        self.action_vec = np.zeros(self.a_dim)
        self.action_vec[self.cur_action] = 1
        self.action_prob = np.full(self.a_dim, 1. / self.a_dim)
        self.s_batch = [np.zeros(s_dim)]
        self.a_batch = [self.action_vec]
        self.p_batch = [np.full(self.a_dim, 1. / self.a_dim)]
        self.r_batch = []
        self.entropy_record = []
        if len(self.s_batch) == 0:
            self.state = [np.zeros(self.s_dim)]
        else:
            self.state = np.array(self.s_batch[-1], copy=True)
        # entropy weight decay
        self.epoch = 0
        self.interval_reward = 0
        self.best_reward = 0
        self.best_interval = -1
        self.entropy_weight_decay = 0.9
        self.decay_interval = 3
        self.low_bondary = 0

    def update_state(self, new_state):
        # if len(self.s_batch) == 0:
        #     self.state = [np.zeros(self.s_dim)]
        # else:
        #     self.state = np.array(self.s_batch[-1], copy=True)

        self.state = np.roll(self.state, -1, axis=1)

        for i in range(self.s_dim[0]):
            for j in range(len(new_state[i])):
                self.state[i, -j-1] = new_state[i][j]

    def inference(self, states,masks):
        self.action_prob = self.actor.predict(
            np.reshape(states, (1, self.s_dim[0], self.s_dim[1])))
        prob_temp = self.action_prob.copy()
        if masks[0]:
            # video 0 completely downloaded or not in order or buffer over 3s
            prob_temp[0:3] = [0] * 3
        if masks[1]:
            # video 1 completely downloaded or not in order or buffer over 3s
            prob_temp[3:6] = [0] * 3
        if masks[2]:
            # video 2 completely downloaded or not in order or buffer over 3s
            prob_temp[6:9] = [0] * 3
        if masks[3]:
            # video 3 completely downloaded or not in order or buffer over 3s
            prob_temp[9:12] = [0] * 3
        if masks[4]:
            # video 4 completely downloaded or not in order or buffer over 3s
            prob_temp[12:15] = [0] * 3
        if masks[5]:
            # Currently playing video should be downloaded immediately
            prob_temp[3:15] = [0] * 12
        action = self.prob_temp.argmax()
        if not any(prob_temp[0:15]):
            action = 15
        self.action_vec = np.zeros(self.a_dim)
        self.action_vec[action] = 1
        self.lst_action = self.cur_action
        self.cur_action = action
        self.entropy_record.append(compute_entropy(self.action_prob))
        return self.action_prob

    def predict(self, mode, masks):
        self.action_prob = self.actor.predict(
            np.reshape(self.state, (1, self.s_dim[0], self.s_dim[1])))
        prob_temp = copy.deepcopy(self.action_prob)
        # prob_temp = self.action_prob
        if masks[0]:
            # video 0 completely downloaded or not in order or buffer over 3s
            prob_temp[0:3] = [0] * 3
        if masks[1]:
            # video 1 completely downloaded or not in order or buffer over 3s
            prob_temp[3:6] = [0] * 3
        if masks[2]:
            # video 2 completely downloaded or not in order or buffer over 3s
            prob_temp[6:9] = [0] * 3
        if masks[3]:
            # video 3 completely downloaded or not in order or buffer over 3s
            prob_temp[9:12] = [0] * 3
        if masks[4]:
            # video 4 completely downloaded or not in order or buffer over 3s
            prob_temp[12:15] = [0] * 3
        if masks[5]:
            # Currently playing video should be downloaded immediately
            prob_temp[3:15] = [0] * 12
        if mode == 'train':
            prob_sum = np.sum(prob_temp)
            action_cumsum = np.cumsum(prob_temp)
            hitcount = np.zeros(self.a_dim)
            for i in range(1):
                rdm = np.random.randint(1, 10000) / float(10000) * prob_sum
                hit = (action_cumsum > rdm).argmax()
                hitcount[hit] = hitcount[hit] + 1
            action = hitcount.argmax()
        elif mode == 'test':
            action = prob_temp.argmax()
        if not any(prob_temp[0:15]):
            action = 15
        # self.action_prob = prob_temp
        self.action_vec = np.zeros(self.a_dim)
        self.action_vec[action] = 1
        self.lst_action = self.cur_action
        self.cur_action = action
        self.entropy_record.append(compute_entropy(self.action_prob))

    def update_batch(self):
        self.s_batch.append(self.state)
        self.p_batch.append(self.action_prob)
        self.a_batch.append(self.action_vec)

    def reset(self):
        self.lst_action = self.default_action
        self.cur_action = self.default_action

        self.action_vec = np.zeros(self.a_dim)
        self.action_vec[self.cur_action] = 1

        self.s_batch.append(np.zeros(self.s_dim))
        self.a_batch.append(self.action_vec)
        self.p_batch.append(np.full(self.a_dim, 1. / self.a_dim))

    def clear_batch(self):
        del self.s_batch[:]
        del self.a_batch[:]
        del self.p_batch[:]
        del self.r_batch[:]
        del self.entropy_record[:]

    def update_reward(self, reward):
        self.r_batch.append(reward)

    def update_entropy_weight(self, entropy_weight):
        self.actor.update_beta(entropy_weight)

    def entropy_w_decay(self, reward_sum):
        self.epoch += 1
        if self.epoch % REWARD_INTERVAL != 0:
            self.interval_reward += reward_sum
        else:
            cur_interval = self.epoch / REWARD_INTERVAL
            cur_entropy_weight = self.actor.beta.eval()
            print("[" + self.name + "]:")
            print("Last entropy weight:" + str(format(cur_entropy_weight, '.2f')))
            print("Current interval:" + str(format(cur_interval, '.0f')))
            self.interval_reward /= REWARD_INTERVAL
            # first interval or update
            if self.epoch == REWARD_INTERVAL or self.interval_reward > self.best_reward * 1.01:
                self.best_reward = self.interval_reward
                self.best_interval = cur_interval
            elif cur_interval - self.decay_interval >= self.best_interval and cur_entropy_weight > self.low_bondary:
                new_entropy_weight = max(cur_entropy_weight * self.entropy_weight_decay, self.low_bondary)
                self.update_entropy_weight(new_entropy_weight)
                self.best_interval = cur_interval
                print("Update entropy weight:" + str(format(new_entropy_weight, '.2f')))
            else:
                print("Best interval:" + str(format(self.best_interval, '.0f')))
            self.interval_reward = 0

    def compute_gradients(self, s_batch, a_batch, p_batch, r_batch, terminal):
        """
        batch of s, a, r is from samples in a sequence
        the format is in np.array([batch_size, s/a/r_dim])
        terminal is True when sequence ends as a terminal state

        v_batch is the prediction of critic network, aka V(s)
        R_batch is the returns:
            if forward/backward td loss : is the culmulative disconted reward, maybe Q(s, a)?
            if gae : is gae + V(s)
        """
        assert s_batch.shape[0] == a_batch.shape[0]
        assert s_batch.shape[0] == r_batch.shape[0]

        r_batch = self.reward_scalling(r_batch)

        batch_size = s_batch.shape[0]
        ba_batch = self.critic.predict(s_batch)
        #za_size = z_batch.shape[0]

        #v_batch = np.zeros(r_batch.shape)
        #for i in range(za_size):
        #     v_batch[i,0] = max(z_batch[i,:])
        #    v_batch[i,0] = z_batch[i,0] \
        #                   + pow(z_batch[i,1],2) \
        #                   + pow(z_batch[i,2],3) \
        #                   + pow(z_batch[i,3],4)
        R_batch = np.zeros(r_batch.shape)
        v_batch = np.zeros(r_batch.shape)

        for i in range(batch_size):
            v_batch[i, 0] = ba_batch[i]

        if terminal:
            R_batch[-1, 0] = 0  # terminal state
        else:
            R_batch[-1, 0] = v_batch[-1, 0]  # boot strap from last state

        R_batch = self.compute_GAE_n_step(batch_size, R_batch, r_batch, v_batch, NSTEP)
        td_batch = R_batch - v_batch

        actor_gradients = self.actor.get_gradients(s_batch, a_batch, p_batch, td_batch)
        critic_gradients = self.critic.get_gradients(s_batch, R_batch)

        return actor_gradients, critic_gradients, td_batch

    def compute_GAE(self, batch_size, R_batch, r_batch, v_batch):
        lastgaelam = 0
        for t in reversed(range(batch_size - 1)):
            delta = r_batch[t] + self.gamma * v_batch[t + 1, 0] - v_batch[t, 0]
            lastgaelam = delta + self.gamma * self.lamda * lastgaelam
            R_batch[t, 0] = lastgaelam + v_batch[t, 0]
        return R_batch

    def compute_GAE_n_step(self, batch_size, R_batch, r_batch, v_batch, n):
        """
        If n == batch_size, this is equal to compute_GAE(), but much slower.
        """
        delta_list = np.zeros(n)
        delta_count = 0
        lastgaelam = 0
        for t in reversed(range(batch_size - 1)):
            delta = r_batch[t] + self.gamma * v_batch[t + 1, 0] - v_batch[t, 0]
            delta_list = np.roll(delta_list, 1)
            delta_list[0] = delta
            delta_count = min(delta_count + 1, n)
            gae = 0
            for i in range(delta_count):
                gae = gae + math.pow(self.gamma * self.lamda, i) * delta_list[i]
            R_batch[t, 0] = gae + v_batch[t, 0]
        return R_batch

    # 前向TD_loss
    def forward_td_loss(self, batch_size, R_batch, r_batch, v_batch):
        for t in range(batch_size - 1):
            n = batch_size - t
            # n-step
            if(n > 8):
                n = 8
            temp = np.zeros(n)
            temp[-1] = r_batch[t + n - 1]

            for i in reversed(range(n - 1)):
                temp[i] = (1 - self.gamma) * r_batch[t + i] + self.gamma * temp[i + 1]

            R_batch[t, 0] = temp[0]

        return R_batch

    # 后向TD_loss
    def backward_td_loss(self, batch_size, R_batch, r_batch, v_batch):
        for t in reversed(range(batch_size - 1)):
            R_batch[t, 0] = r_batch[t] + self.gamma * R_batch[t + 1, 0]

        return R_batch

    def reward_scalling(self, raw_r):
        raw_r = np.array(raw_r)
        std = np.std(raw_r)
        mean = np.mean(raw_r)
        # print('mean='+str(mean)+',std='+str(std))
        scal_r = raw_r / (std + 1e-5)

        return scal_r


class ActorNetwork(object):
    """
    Input to the network is the state, output is the distribution
    of all actions.
    """         
    def __init__(self, sess, state_dim, action_dim, learning_rate, name, entropy_weight):
        self.name = name
        self.sess = sess
        self.s_dim = state_dim
        self.a_dim = action_dim
        self.lr_rate = learning_rate
        # self.beta = ENTROPY_WEIGHT
        self.beta = tf.Variable(entropy_weight, dtype=tf.float32)
        self.new_beta = tf.placeholder(tf.float32)
        self.set_beta_op = self.beta.assign(self.new_beta)
        self.old_pi = tf.placeholder(tf.float32, [None, self.a_dim])
        self.old_out = tf.clip_by_value(self.old_pi, ACTION_EPS, 1. - ACTION_EPS)
        self.R = tf.placeholder(tf.float32, [None, 1])

        # Selected action, 0-1 vector
        self.acts = tf.placeholder(tf.float32, [None, self.a_dim])

        # Create the actor network
        self.obs, self.pi = self.create_actor_network()
        self.real_out = tf.clip_by_value(self.pi, ACTION_EPS, 1. - ACTION_EPS)
        self.log_prob = tf.log(tf.reduce_sum(tf.multiply(self.real_out, self.acts), reduction_indices=1, keepdims=True))

        # Get all network parameters
        self.network_params = \
            tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=self.name+'_actor')

        # Set all network parameters
        self.input_network_params = []
        for param in self.network_params:
            self.input_network_params.append(
                tf.placeholder(tf.float32, shape=param.get_shape()))
        self.set_network_params_op = []
        for idx, param in enumerate(self.input_network_params):
            self.set_network_params_op.append(self.network_params[idx].assign(param))
        # assign方法返回一个op，本身不进行赋值，run返回的op会将param赋值给network_params

        # This will be provided by the critic network
        self.adv = tf.placeholder(tf.float32, [None, 1])

        # Compute the objective (log action_vector and entropy)
        self.entropy = - tf.multiply(self.real_out, tf.log(self.real_out + ENTROPY_EPS))
        self.ppo2loss = - tf.minimum(self.r(self.real_out, self.old_out, self.acts) * self.adv,
                    tf.clip_by_value(self.r(self.real_out, self.old_out, self.acts), 1 - EPSILON, 1 + EPSILON) * self.adv)  # 对应Zwei式(12)
        self.loss = tf.reduce_mean(self.ppo2loss) - self.beta * tf.reduce_mean(self.entropy) # 对应Zwei式(15)

        # Combine the gradients here
        self.actor_gradients = tf.gradients(self.loss, self.network_params)

        # Optimization Op
        self.optimize = tf.train.RMSPropOptimizer(self.lr_rate,momentum = 0.2).\
            apply_gradients(zip(self.actor_gradients, self.network_params))

    def create_actor_network(self):
        with tf.variable_scope(self.name+'_actor'):
            inputs = tflearn.input_data(shape=[None, self.s_dim[0], self.s_dim[1]])
            dense_net_0 = tflearn.activations.leaky_relu(tflearn.fully_connected(inputs, 128, activation = 'linear'),alpha=leaky)
            dense_net_1 = tflearn.activations.leaky_relu(tflearn.fully_connected(dense_net_0, 64, activation = 'linear'),alpha=leaky)
            dense_net_2 = tflearn.activations.leaky_relu(tflearn.fully_connected(dense_net_1, 64, activation = 'linear'),alpha=leaky)
            out = tflearn.fully_connected(dense_net_2, self.a_dim, activation='softmax')

        return inputs, out

    def update_beta(self, new_beta):
        self.sess.run(self.set_beta_op, feed_dict={
            self.new_beta: new_beta
        })

    def r(self, pi_new, pi_old, acts):
        '''important sampling'''
        return tf.reduce_sum(tf.multiply(pi_new, acts), reduction_indices=1, keepdims=True) / \
                tf.reduce_sum(tf.multiply(pi_old, acts), reduction_indices=1, keepdims=True)

    # def train(self, inputs, acts, act_grad_weights):
    #
    #     self.sess.run(self.optimize, feed_dict={
    #         self.obs: inputs,
    #         self.acts: acts,
    #         self.adv: act_grad_weights
    #     })

    def predict(self, inputs):
        action = self.sess.run(self.pi, feed_dict={
            self.obs: inputs
        })
        return action[0]

    def get_gradients(self, s_batch, a_batch, p_batch, td_batch):
        return self.sess.run(self.actor_gradients, feed_dict={
            self.obs: s_batch,
            self.acts: a_batch,
            self.old_pi: p_batch,
            self.adv: td_batch
        })

    def apply_gradients(self, actor_gradients):
        return self.sess.run(self.optimize, feed_dict={
            i: d for i, d in zip(self.actor_gradients, actor_gradients)
        })

    def get_network_params(self):
        return self.sess.run(self.network_params)

    def set_network_params(self, input_network_params):
        self.sess.run(self.set_network_params_op, feed_dict={
            i: d for i, d in zip(self.input_network_params, input_network_params)
        })

class CriticNetwork(object):
    """
    Input to the network is the state and action, output is V(s).
    On policy: the action must be obtained from the output of the Actor network.
    """
    def __init__(self, sess, state_dim, learning_rate, name):
        self.name = name
        self.sess = sess
        self.s_dim = state_dim
        self.lr_rate = learning_rate

        # Create the critic network
        self.inputs, self.val = self.create_critic_network()

        # Get all network parameters
        self.network_params = \
            tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=self.name+'_critic')

        # Set all network parameters
        self.input_network_params = []
        for param in self.network_params:
            self.input_network_params.append(
                tf.placeholder(tf.float32, shape=param.get_shape()))
        self.set_network_params_op = []
        for idx, param in enumerate(self.input_network_params):
            self.set_network_params_op.append(self.network_params[idx].assign(param))

        # Network target V(s)
        self.td_target = tf.placeholder(tf.float32, [None, 1])

        # Temporal Difference, will also be weights for actor_gradients
        self.td = tf.subtract(self.td_target, self.val)

        # Mean square error
        self.loss = tflearn.mean_square(self.td_target, self.val)

        # Compute critic gradient
        self.critic_gradients = tf.gradients(self.loss, self.network_params)

        # Optimization Op
        self.optimize = tf.train.RMSPropOptimizer(self.lr_rate,momentum=0.2).\
            apply_gradients(zip(self.critic_gradients, self.network_params))

    def create_critic_network(self):
        with tf.variable_scope(self.name+'_critic'):
            inputs = tflearn.input_data(shape=[None, self.s_dim[0], self.s_dim[1]])
            dense_net_0 = tflearn.activations.leaky_relu(tflearn.fully_connected(inputs, 128, activation = 'linear'),alpha=leaky)
            dense_net_1 = tflearn.activations.leaky_relu(tflearn.fully_connected(dense_net_0, 64, activation = 'linear'),alpha=leaky)
            dense_net_2 = tflearn.activations.leaky_relu(tflearn.fully_connected(dense_net_1, 64, activation = 'linear'),alpha=leaky)
            out = tflearn.fully_connected(dense_net_2, 1, activation='linear')

            return inputs, out

    def train(self, inputs, td_target):
        return self.sess.run([self.loss, self.optimize], feed_dict={
            self.inputs: inputs,
            self.td_target: td_target
        })

    def predict(self, inputs):
        return self.sess.run(self.val, feed_dict={
            self.inputs: inputs
        })

    def get_td(self, inputs, td_target):
        return self.sess.run(self.td, feed_dict={
            self.inputs: inputs,
            self.td_target: td_target
        })

    def get_gradients(self, inputs, td_target):
        return self.sess.run(self.critic_gradients, feed_dict={
            self.inputs: inputs,
            self.td_target: td_target
        })

    def apply_gradients(self, critic_gradients):
        return self.sess.run(self.optimize, feed_dict={
            i: d for i, d in zip(self.critic_gradients, critic_gradients)
        })

    def get_network_params(self):
        return self.sess.run(self.network_params)

    def set_network_params(self, input_network_params):
        self.sess.run(self.set_network_params_op, feed_dict={
            i: d for i, d in zip(self.input_network_params, input_network_params)
        })


def discount(x, gamma):
    """
    Given vector x, computes a vector y such that
    y[i] = x[i] + gamma * x[i+1] + gamma^2 x[i+2] + ...
    """
    out = np.zeros(len(x))
    out[-1] = x[-1]
    for i in reversed(range(len(x)-1)):
        out[i] = x[i] + gamma*out[i+1]
    assert x.ndim >= 1
    # More efficient version:
    # scipy.signal.lfilter([1],[1,-gamma],x[::-1], axis=0)[::-1]
    return out


def compute_entropy(x):
    """
    Given vector x, computes the entropy
    H(x) = - sum( p * log(p))
    """
    H = 0.0
    for i in range(len(x)):
        if 0 < x[i] < 1:
            H -= x[i] * np.log2(x[i])
    return H


def build_summaries():
    td_loss = tf.Variable(0.)
    tf.summary.scalar("TD_loss", td_loss)
    eps_total_reward = tf.Variable(0.)
    tf.summary.scalar("Eps_total_reward", eps_total_reward)
    min_reward = tf.Variable(0.)
    tf.summary.scalar("Min_reward",min_reward)
    avg_entropy = tf.Variable(0.)
    tf.summary.scalar("Avg_entropy", avg_entropy)

    summary_vars = [td_loss, eps_total_reward,min_reward, avg_entropy]
    summary_ops = tf.summary.merge_all()

    return summary_ops, summary_vars
