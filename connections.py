import typing
from typing import Union, List, Any, Tuple
from collections.abc import Iterable, Sized
import collections
import numpy
import sounddevice
import warnings
import time
import copy
import sys
import traceback
import struct
import wave
import math
from math import sqrt,sin,cos,pi
import threading
ceil = lambda n: -int(n//-1)

def _is_type(obj):
    """判断 obj 是否代表一个类型（含 typing 泛型）"""
    if obj is Any or obj is type(None):
        return True
    if isinstance(obj, type):
        return True
    if typing.get_origin(obj) is not None:  # 泛型如 List[int]
        return True
    if getattr(obj, '__module__', '') == 'typing':  # Union, Optional 等
        return True
    return False
def is_type_compatible(a_type, b_type):
    """
    统一接口：
    - 若 a_type 是类型，则检查两个类型的兼容性（子类型关系）
    - 若 a_type 是普通值，则检查该值是否符合 b_type 的类型约束
    """
    # ────────────── 分支：值检查 ──────────────
    if not _is_type(a_type):
        obj = a_type          # 重命名以表意
        expected = b_type

        # Any 接受一切
        if expected is Any:
            return True

        # 提取 origin 和 args
        origin = typing.get_origin(expected)
        args = typing.get_args(expected)
        if expected is float and isinstance(obj, int):
            return True
        # 1. 基础类型（int, str, list, dict, ...）
        if origin is None:
            if isinstance(expected, type):
                return isinstance(obj, expected)
            return False

        # 2. Union / Optional
        if origin is Union:
            return any(is_type_compatible(obj, arg) for arg in args)

        # 3. 容器泛型（List, Dict, Tuple 等）
        if not isinstance(obj, origin):
            return False

        if not args:   # 未参数化，例如 List，不检查内部
            return True

        if origin is list or origin is set:
            return all(is_type_compatible(e, args[0]) for e in obj)

        if origin is dict:
            key_t, val_t = args
            return all(is_type_compatible(k, key_t) and is_type_compatible(v, val_t) 
                       for k, v in obj.items())

        if origin is tuple:
            # 定长或可变长
            if len(args) == 2 and args[1] is Ellipsis:
                return all(is_type_compatible(e, args[0]) for e in obj)
            if len(obj) != len(args):
                return False
            return all(is_type_compatible(e, t) for e, t in zip(obj, args))

        # 其他泛型暂放行
        return True

    # ────────────── 分支：类型兼容性 ──────────────
    # 原有的逻辑，基本不变，仅移除无效的 Optional 分支
    if a_type is Any or b_type is Any:
        return True

    if a_type == b_type:
        return True

    origin_b = typing.get_origin(b_type)
    origin_a = typing.get_origin(a_type)

    # b 是 Union
    if origin_b is Union:
        return any(is_type_compatible(a_type, arg) for arg in typing.get_args(b_type))

    # a 是 Union
    if origin_a is Union:
        return all(is_type_compatible(arg, b_type) for arg in typing.get_args(a_type))

    # b 是普通类
    if isinstance(b_type, type):
        if origin_a is not None:
            return issubclass(origin_a, b_type)
        elif isinstance(a_type, type):
            return issubclass(a_type, b_type)
        else:
            return False

    # b 是参数化泛型
    args_b = typing.get_args(b_type)
    if origin_b is not None:
        if origin_a is None:
            if not isinstance(a_type, type):
                return False
            return issubclass(a_type, origin_b)  # 宽松：未参数化视为 Any
        else:
            if not issubclass(origin_a, origin_b):
                return False
            args_a = typing.get_args(a_type)
            if not args_b:
                return True
            if len(args_a) != len(args_b):
                return not args_a   # a 未参数化则兼容
            return all(is_type_compatible(a, b) for a, b in zip(args_a, args_b))

    return False
def parse_input_pointer(pointer):
    if pointer == None:
        return None, None
    elif pointer == multi:
        #return multi, multi
        return None, None
    elif '#' in pointer:
        get_id, get_port = pointer.split('#')
        get_id = get_id.strip()
        try:
            get_port = int(get_port.strip())
        except ValueError:
            get_port = None
    else:
        get_id = pointer
        get_port = 0
    return get_id, get_port
class none: #输入未连接
    def __init__(self) -> None:
        pass
class undefined: #访问的节点输出不存在
    #pointer: Union(None_Type,str)
    def __init__(self,pointer) -> None:
        self.pointer = pointer
class invalid_node: #节点不存在于库中
    def __init__(self, node) -> None:
        self.node = node
class error: #节点运行出错的结果
    error: Exception
    def __init__(self, error: Exception):
        self.error = error
    def __repr__(self):
        return '''error: {}
{}'''.format(self.error,''.join(traceback.format_exception(self.error)))
class invalid_output: #访问的节点没有正常输出
    returning: Any
    def __init__(self, returning):
        self.returning = returning
    def __repr__(self):
        return "invalid_output: "+repr(self.returning)
class multi: #可能具有更多输入
    pass
'''def is_stereo(audioframe):
    if len(audioframe) == 0:
        return True
    else:
        return isinstance(audioframe[0], list)'''
def default_args(args):
    args_dict = {}
    for i in args:
        if 'default' in i:
            args_dict[i['id']] = i['default']
    return args_dict
Audioframe = Tuple[int, List[List[Union[float,int]]]]
#                 采样率      每个声道数据
def get_audioframe_length(audioframe: Audioframe):
    return len(audioframe[1][0])
def calc_audioframe_time(audioframe: Audioframe):
    if len(audioframe[1]) == 0:
        return 0
    else:
        return get_audioframe_length(audioframe)/audioframe[0]
intercept_attribute = ['__module__', '__firstlineno__', '__static_attributes__', '__dict__', '__weakref__', '__doc__']
def _oscilloscope_gui(data_queue, control_queue, xy_mode_val):
    """子进程入口：负责所有 matplotlib 操作"""
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.widgets import Slider
    import queue

    plt.rcParams['font.family'] = 'SimHei'
    plt.rcParams['axes.unicode_minus'] = False
    #matplotlib.pyplot.rcParams['font.family'] = 'SimHei' # 黑体
    #matplotlib.pyplot.rcParams['axes.unicode_minus'] = False # 正常显示负号
    fig, ax = plt.subplots()
    if fig.canvas.manager != None:
        fig.canvas.manager.set_window_title('简单示波器')
    plt.subplots_adjust(bottom=0.2)

    ax_slider = plt.axes((0.15, 0.05, 0.7, 0.03))
    slider = Slider(ax_slider, 'XY模式', 0, 1, valinit=int(xy_mode_val.value), valstep=1)

    def on_slider(val):
        xy_mode_val.value = bool(val)
    slider.on_changed(on_slider)

    line_x, = ax.plot([], [], '#ffb3b3', label='通道X/XY模式绘图') #label=Ch X, 'b'
    line_y, = ax.plot([], [], '#a6d2ff', label='通道Y') #label=Ch Y, 'r'
    ax.legend(loc='upper right')

    latest_data = {'x': None, 'y': None, 'xy_mode': False, 'color':{'Ch_x':'#ffb3b3','Ch_y':'#a6d2ff'}}
    x, y1, y2 = [], [], []
    def update_plot(frame):
        nonlocal latest_data
        try:
            while True:
                latest_data = data_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            cmd = control_queue.get_nowait()
            if cmd == 'STOP':
                plt.close(fig)
                return
        except queue.Empty:
            pass

        ch_x = latest_data.get('x')
        ch_y = latest_data.get('y')
        #print(ch_x)
        xy_mode = latest_data.get('xy_mode', False)
        
        color = latest_data.get('color', {'Ch_x':'#ffb3b3','Ch_y':'#a6d2ff'})

        x.clear()
        y1.clear()
        y2.clear()
        if type(ch_x) == list: # != none
            channel_x = ch_x  #ch_x, cnts_nodes.auto_mono(inputs[0])[1][0]
            index_x_max = len(channel_x)-1 #与len_x不同
        else:
            channel_x = None
            index_x_max = 0
        if type(ch_y) == list: # != none
            channel_y = ch_y# cnts_nodes.auto_mono()[1][0]
            index_y_max = len(channel_y)-1 #与len_y不同
        else:
            channel_y = None
            index_y_max = 0
            
        #index_reference_max = max(get_audioframe_length(inputs[0]),get_audioframe_length(inputs[0]))-1 #与reference_length不同，作区分
        index_reference_max = max(index_x_max,index_y_max)
        #self.ax.clear()
        line_x.set_color(color['Ch_x'])
        line_y.set_color(color['Ch_y'])
        if index_reference_max > 0:
            if xy_mode: #args['xy_mode']
                if channel_x == None:
                    for i in range(index_reference_max+1):
                        x.append(0.0)
                else:
                    for i in range(index_reference_max+1):
                        x.append(channel_x[round(i*index_x_max/index_reference_max)]) #self.x.append(channel_x[round(i/index_reference_max*index_x_max)])
                if channel_y == None:
                    for i in range(index_reference_max+1):
                        y1.append(0.0)
                else:
                    for i in range(index_reference_max+1):
                        y1.append(channel_y[round(i*index_y_max/index_reference_max)]) #self.y1.append(channel_y[round(i/index_reference_max*index_x_max)])
                #self.ax.plot(x,y1)
                line_x.set_data(x, y1)
                line_y.set_data([], [])
            else:
                for i in range(index_reference_max+1):
                    x.append(i)
                if channel_x != None:
                    for i in range(index_reference_max+1):
                        y1.append(channel_x[round(i*index_x_max/index_reference_max)]) #先乘后除，避免损失精度
                    line_x.set_data(x, y1)
                else:
                    line_x.set_data([], [])
                if channel_y != None:
                    for i in range(index_reference_max+1):
                        y2.append(channel_y[round(i*index_y_max/index_reference_max)])
                    line_y.set_data(x, y2)
                else:
                    line_y.set_data([], [])
        
        ax.relim()
        ax.autoscale_view()
        #print()
        return line_x, line_y

    ani = animation.FuncAnimation(fig, update_plot, interval=50, blit=False)
    plt.show()


class cnts_nodes:
    @staticmethod
    def auto_function(audio: Audioframe, function):
        new = (audio[0],[])
        for channel in audio[1]:
            new[1].append([function(sample) for sample in channel])
        return new
    @staticmethod
    def auto_mono(audioframe: Audioframe):
        new = (audioframe[0],[[0.0 for i in range(get_audioframe_length(audioframe))]])
        for channel in audioframe[1]:
            for sample_point in range(len(channel)):
                new[1][0][sample_point] += channel[sample_point]
        return new
    class passer: #一个无用节点，也是node原型
        #输入输出，node必备
        inputs_type = [{'label':'输入','type':Audioframe}]
        outputs_type = [{'label':'输出','type':Audioframe}]
        args = []
        def process(self, args, inputs): #处理函数，必备
            audioframe = inputs[0]
            '''
            if is_stereo(audioframe):
                new = []
                for i in audioframe:
                    new.append(i.copy())
                return [new]
            else:
                return [audioframe.copy()]
            '''
            new = (audioframe[0],[])
            for i in audioframe[1]:
                new[1].append(i.copy())
            return [new]
        def __init__(self, mixer, local_node_data):
            self.mixer = mixer
            self.local_node_data = local_node_data
            
        def unload(self) -> dict: #可以不定义
            return {}
        def resume(self,hiberdata): #可以不定义
            pass
            
        

    class volume:
        inputs_type = [{'label':'输入', 'type':Audioframe}]
        outputs_type = [{'label':'输出','type':Audioframe}]
        args = [{'id':'volume','label':'音量','default':0.50}]
        def process(self, args, inputs):
            audioframe = inputs[0]
            return [cnts_nodes.auto_function(audioframe, lambda x: x*args['volume'])]
        def __init__(self, mixer, local_node_data) -> None:
            pass

    class mono:
        inputs_type = [{'label':'输入','type':Audioframe}]
        outputs_type = [{'label':'输出','type':Audioframe}]
        args = []
        def process(self, args, inputs):
            audioframe = inputs[0]
            
            return [cnts_nodes.auto_mono(audioframe)]
            #return [new]
        def __init__(self, mixer, local_node_data) -> None:
            pass

    class audio_player:
        inputs_type = []
        outputs_type = [{'label': '音频播放', 'type': Audioframe}]
        args = [
            {'id': 'audio_file', 'default': None},          # 音频文件路径（WAV）
            {'id': 'audio_data', 'default': (8000, [[0,0.25,0.5,0.75,1,0.75,0.5,0.25,0,-0.25,-0.5,-0.75,-1,-0.75,-0.5,-0.25]*256])},
            {'id': 'loop', 'default': True},
        ]

        def __init__(self, mixer, local_node_data):
            self.mixer = mixer
            args = local_node_data['args']
            self.loop = args.get('loop', True)

            # 加载音频数据
            if args.get('audio_file') is not None:
                self.sample_rate, self.audio_channels = self._load_wav(args['audio_file'])
            else:
                # 使用内置数据
                data_tuple = args.get('audio_data', (8000, [[0.0]*100]))
                self.sample_rate = data_tuple[0]
                self.audio_channels = [list(ch) for ch in data_tuple[1]]  # 确保是 list

            self.num_channels = len(self.audio_channels)
            self.num_frames = len(self.audio_channels[0]) if self.audio_channels else 0
            self.pointer = 0.0   # 以秒为单位

        def _load_wav(self, filename):
            """使用标准库 wave 读取 WAV 文件，返回 (sample_rate, [ch1, ch2, ...])"""
            try:
                with wave.open(filename, 'rb') as wf:
                    nch = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    sr = wf.getframerate()
                    nframes = wf.getnframes()
                    raw = wf.readframes(nframes)

                    # 将原始字节解包为样本值
                    if sampwidth == 1:      # 8-bit PCM, unsigned
                        fmt = f'{len(raw)}B'
                        samples = struct.unpack(fmt, raw)
                        samples = [(s - 128) / 128.0 for s in samples]
                    elif sampwidth == 2:    # 16-bit signed
                        fmt = f'{len(raw)//2}h'
                        samples = struct.unpack(fmt, raw)
                        samples = [s / 32768.0 for s in samples]
                    elif sampwidth == 4:    # 32-bit signed
                        fmt = f'{len(raw)//4}i'
                        samples = struct.unpack(fmt, raw)
                        samples = [s / 2147483648.0 for s in samples]
                    else:
                        raise ValueError(f'不支持的采样宽度: {sampwidth}')

                    # 分离声道
                    channels = [[] for _ in range(nch)]
                    for i, val in enumerate(samples):
                        channels[i % nch].append(val)
                    return sr, channels
            except Exception as e:
                print(f"加载音频文件失败: {e}，将使用静音")
                return 8000, [[0.0]*100]

        def process(self, args, inputs):
            if self.num_frames == 0:
                return [(self.sample_rate, [[0.0] * int(self.mixer.delta_time * self.sample_rate)])]

            dt = self.mixer.delta_time
            sr = self.sample_rate
            start_frame = int(self.pointer * sr)
            end_frame = int((self.pointer + dt) * sr)
            need_frames = end_frame - start_frame

            # 边界检查：如果请求的帧数超出剩余音频，则补零并处理循环
            new_channels = []
            for ch in self.audio_channels:
                out = ch[start_frame : min(end_frame, self.num_frames)]
                if len(out) < need_frames:
                    out += [0.0] * (need_frames - len(out))
                new_channels.append(out)

            # 更新指针
            self.pointer += dt
            total_time = self.num_frames / sr if sr > 0 else 0
            if self.pointer >= total_time:
                if self.loop:
                    self.pointer %= total_time
                else:
                    self.pointer = total_time
            #print(len(new_channels))
            return [(sr, new_channels)]

        def unload(self):
            return {'pointer': self.pointer}

        def resume(self, data):
            self.pointer = data.get('pointer', 0.0)


    class device_input:
        inputs_type = []
        outputs_type = [{'label': '音频输入', 'type': Audioframe}]
        args = [
            {'id': 'device', 'label': '设备ID', 'default': None},
            {'id': 'latency', 'label': '延迟', 'default': 'low'},
            {'id': 'channels', 'label': '声道数', 'defalt': None}
        ]

        def __init__(self, mixer, local_node_data):
            self.mixer = mixer
            args = local_node_data['args']
            self.device = args.get('device', None)
            self.latency = args.get('latency', 'low')
            self.stream = None
            self.buffer = collections.deque(maxlen=32768)
            self.channels = args.get('channels',None)               # 默认单声道，防止为0
            self.sample_rate = 48000        # 默认采样率
            self._started = False

        def _open_stream(self):
            if self.channels == None:
                # 自动检测设备支持的通道数
                try:
                    info = sounddevice.query_devices(self.device, 'input')
                    # 使用设备的最大输入通道数（立体声通常为2，多通道声卡会更多）
                    self.channels = info['max_input_channels']
                    self.sample_rate = int(info['default_samplerate'])
                except Exception as e:
                    print(f"查询设备失败，使用默认参数: {e}")
                    self.channels = 2          # 失败时默认立体声
                    self.sample_rate = 48000

            def callback(indata, frames, time, status):
                if status:
                    print(f"Input status: {status}")
                # indata 形状为 (frames, channels)
                for i in range(frames):
                    self.buffer.append(indata[i].tolist())

            try:
                self.stream = sounddevice.InputStream(
                    samplerate=self.sample_rate,
                    device=self.device,
                    channels=self.channels,   # 自动适应通道数
                    callback=callback,
                    latency=self.latency,
                    dtype='float32'
                )
                self.stream.start()
                self._started = True
                print(f"输入设备已启动: 采样率={self.sample_rate}, 通道数={self.channels}")
            except Exception as e:
                print(f"无法打开输入设备: {e}")
                self.stream = None
                self._started = False

        def process(self, args, inputs):
            # 确保设备已启动
            if not self._started:
                self._open_stream()
                if not self._started:
                    # 启动失败，返回静音帧
                    out_frames = max(1, int(self.mixer.delta_time * self.mixer.reference_sample_rate))
                    return [(self.mixer.reference_sample_rate, [[0.0] * out_frames])]
                else:
                    time.sleep(0.05)  # 给缓冲区少量时间积累数据

            # 计算需要输出的帧数（跟随主时钟）
            target_frames = max(1, int(self.mixer.delta_time * self.mixer.reference_sample_rate))
            # 转换为输入采样率下的帧数
            in_needed = max(1, int(target_frames * self.sample_rate / self.mixer.reference_sample_rate))

            # 从缓冲区取数据，不足补零
            raw_frames = []
            for _ in range(in_needed):
                if self.buffer:
                    raw_frames.append(self.buffer.popleft())
                else:
                    raw_frames.append([0.0] * self.channels)

            # 构建多声道输出
            channels_data = []
            for ch in range(self.channels):
                channels_data.append([frame[ch] for frame in raw_frames])

            return [(self.sample_rate, channels_data)]

        def unload(self):
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
                self.stream = None
            self.buffer.clear()
        

    class device_output:
        inputs_type = [{'label': '音频输出', 'type': Audioframe}]
        outputs_type = []
        args = [
            {'id': 'device', 'label': '设备ID', 'default': None},
            {'id': 'latency', 'label': '延迟', 'default': 'low'},
            {'id': 'output_sample_rate', 'label': '输出采样率', 'default': None}
        ]
        local_node_data = {'id':'未初始化'}
        def __init__(self, mixer, local_node_data):
            self.mixer = mixer
            args = local_node_data['args']
            self.device = args.get('device', None)
            self.latency = args.get('latency', 'low')
            self.output_sr = args.get('output_sample_rate') or mixer.reference_sample_rate
            self.stream = None
            self.buffer = collections.deque(maxlen=32768)
            self.channels = 0
            self._started = False
            self.local_node_data = local_node_data

        def _open_stream(self, sr, channels):
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()

            # 检查设备最大输出通道数，限制实际使用的通道数
            max_ch = channels
            try:
                info = sounddevice.query_devices(self.device, 'output')
                max_ch = info['max_output_channels']
            except Exception:
                pass
            self.channels = min(channels, max_ch)
            #if self.channels < channels:
            #    print(f"节点 {self.local_node_data['id']}: 输出通道数从 {channels} 限制为 {self.channels}")

            def callback(outdata, frames, time, status):
                if status:
                    print(f'cnts_nodes.device_output 节点 {self.local_node_data["id"]} : {status}')
                out = []
                for _ in range(frames):
                    if self.buffer:
                        out.append(self.buffer.popleft())
                    else:
                        out.append([0.0] * self.channels)
                outdata[:] = numpy.array(out, dtype=numpy.float32)

            self.stream = sounddevice.OutputStream(
                samplerate=sr,
                device=self.device,
                channels=self.channels,
                callback=callback,
                latency=self.latency,
                dtype='float32'
            )
            self.stream.start()
            self._started = True

        @staticmethod
        def _adapt_channels(channels_data, target_channels):
            if len(channels_data) <= target_channels:
                return channels_data[:target_channels]
            # 计算每个输入声道对目标声道的贡献次数
            repeat_count = [0] * target_channels
            for i in range(len(channels_data)):
                repeat_count[i % target_channels] += 1
            # 初始化目标声道
            length = len(channels_data[0])
            adapted = [ [0.0]*length for _ in range(target_channels) ]
            for i, ch in enumerate(channels_data):
                tgt = i % target_channels
                # 根据叠加数量计算衰减：每个声道平均分配能量（等功率）
                scale = 1.0 / math.sqrt(repeat_count[tgt])
                for j in range(length):
                    adapted[tgt][j] += ch[j] * scale
            return adapted
        @staticmethod
        def _resample_channels(in_sr, out_sr, channels_data):
            """直接索引取点重采样（最近邻），返回 (out_sr, [ch1_out, ...])"""
            if in_sr == out_sr:
                return out_sr, channels_data

            num_channels = len(channels_data)
            num_frames_in = len(channels_data[0])
            num_frames_out = int(num_frames_in * out_sr / in_sr)

            t_out = numpy.linspace(0, num_frames_in - 1, num_frames_out)
            indices = numpy.round(t_out).astype(numpy.int32)
            indices = numpy.clip(indices, 0, num_frames_in - 1)

            new_channels = []
            for ch in channels_data:
                arr_in = numpy.asarray(ch, dtype=numpy.float32)
                new_ch = arr_in[indices].tolist()
                new_channels.append(new_ch)
            return out_sr, new_channels
        def process(self, args, inputs):
            audio = inputs[0]
            if audio is none or audio is undefined or not isinstance(audio, tuple):
                return []
            in_sr, channels_data = audio
            if not channels_data or not channels_data[0]:
                return []

            num_channels = len(channels_data)
            out_sr = self.output_sr

            # 打开或重新打开流（若采样率变化或声道数超过设备能力会自适应）
            if not self._started or self.channels != num_channels:
                self._open_stream(out_sr, num_channels)

            # 如果输入声道数大于实际输出声道数，则进行下混
            if num_channels > self.channels:
                channels_data = self._adapt_channels(channels_data, self.channels)

            out_sr, resampled_channels = self._resample_channels(in_sr, out_sr, channels_data)

            num_frames_out = len(resampled_channels[0])
            for i in range(num_frames_out):
                frame = [ch[i] for ch in resampled_channels]
                self.buffer.append(frame)
            return []

        def unload(self):
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
                self.stream = None
            self.buffer.clear()
    class mixer:
        inputs_type = []
        outputs_type = []
        args = [
            {'id':'sample_rate_standard','label':'采样率标准','default':'max'},
        ]
        def process(self, mixer_obj, args, inputs):
            if args['sample_rate_standard'] == 'max':
                sample_rate = -1
                sample_length = -1
                for i in inputs:
                    if len(i[1])>sample_length:
                        sample_length = len(i[1])
                        sample_rate = i[0]
            else:
                sample_rate = -1
                sample_length = sys.maxsize
                for i in inputs:
                    if len(i[1])<sample_length:
                        sample_length = len(i[1])
                        sample_rate = i[0]
            #else:
            #    sample_rate = args['sample_rate_standard']
            channels = -1
            for audioframe in inputs:
                if len(audioframe[1]) > channels:
                    channels = len(audioframe[1])
            new = (sample_rate, [[0 for i in range(sample_length)] for i in range(channels)])
            for audioframe in inputs:
                for channel in range(channels):
                    scale = (len(audioframe[channel])-1)/(sample_length-1)
                    for sample in range(sample_length):
                        new[1][channel][sample] = audioframe[channel][sample*scale]
            return [new]
        def __init__(self, mixer, local_node_data) -> None:
            pass
            
    class stereo_spilt:
        inputs_type = [{'label': '原始立体声音频', 'type': Audioframe}]
        outputs_type = [{'label': '分离声道...', 'type': multi}]
        args = []
        def process(self, args, inputs):
            output = []
            for i in inputs[0][1]:
                output.append((inputs[0][0],[i]))
            #print(len(output[1][1][0]))
            return output
        def __init__(self, mixer, local_node_data) -> None:
            pass
    class console_stdout:
        inputs_type = [{'label':'终端文字输出','type':Any}]
        outputs_type = []
        args = [
            
        ]
        def process(self, args, inputs):
            '''if type(inputs[0]) == invalid_output:
                input = inputs[0].returning
            print()
            if type(inputs[0]) == Exception:
                traceback.print_exception(inputs[0])'''
            print(inputs)
            return []
        def __init__(self, mixer, local_node_data) -> None:
            pass
    class function:
        inputs_type = [{'label':'输入','type':Audioframe}]
        outputs_type = [{'label':'输出','type':Audioframe}]
        args = [
            {'id':'function_code','label':'函数代码','default':'def func(inputs):\n    return inputs'}
        ]
        fxs = {
            'x²': 'func = lambda x: x**2 if x >= 0 else -x**2',
            '√x': 'func = lambda x: x**0.5 if x >= 0 else -((-x)**0.5)',
            'abs': 'func = lambda x: abs(x)',
            'x^x': 'func = lambda x: x**x if x >= 0 else -((-x)**x)',
            '1/x': 'func = lambda x: 1/x if x != 0 else 0',
            'sin': 'func = lambda x: __import__("math").sin(x)',
            'tan': 'func = lambda x: __import__("math").tan(x)',
            '1bit': {'func': 
'''
def func(x):
    new = (x[0],[])
    for channel in x[1]:
        standard = sum(channel)/len(channel)
        Nchannel = []
        for sample in channel:
            if sample > standard:
                Nchannel.append(1.0)
            else:
                Nchannel.append(-1.0)
        new[1].append(Nchannel)
    return new
''', 'audioframe_input': True}
        }
        def process(self, args, inputs):
            if type(args['function_code']) == dict:
                function_code = args['function_code']['func']
                audioframe_input = args['function_code'].get('audioframe_input', False)
            else:
                function_code = args['function_code']
                audioframe_input = False
            local_vars = {'self': self, 'args': args, 'inputs': inputs}
            exec(function_code, {}, local_vars)
            func = local_vars.get('func')
            if not callable(func):
                raise ValueError("未定义名为 'func' 的可调用函数")
            audioframe = inputs[0]
            if audioframe_input:
                new = func(audioframe)
            else:
                
                new = (audioframe[0], [])
                for channel in audioframe[1]: 
                    new[1].append([func(sample) for sample in channel])
            return [new]


        def __init__(self, mixer, local_node_data) -> None:
            pass
# ---------- 将 GUI 函数放在模块最外层（不要在类内） ----------

    # ---------- 节点类 ----------
    class easy_oscilloscope:
        inputs_type = [{'label':'通道X','type':Audioframe}, {'label':'通道Y','type':Audioframe}]
        outputs_type = []
        args = [
            {'id':'color','label':'色彩配置','default':{'Ch_A':'#ffb3b3','Ch_B':'#a6d2ff'}},
            {'id':'xy_mode','label':'xy模式','default':False}
        ]
        info = '''简单的示波器, 需要matplotlib库，GUI运行在子进程中'''

        def __init__(self, mixer, local_node_data):
            import multiprocessing as mp
            import time

            self.mixer = mixer
            self.args_data = local_node_data['args']

            # 共享变量
            self.xy_mode_val = mp.Value('b', self.args_data.get('xy_mode', False))
            self.data_queue = mp.Queue(maxsize=10)
            self.control_queue = mp.Queue()

            # 启动子进程（使用模块级函数作为 target）
            self.gui_proc = mp.Process(
                target=_oscilloscope_gui,
                args=(self.data_queue, self.control_queue, self.xy_mode_val),
                daemon=True
            )
            self.gui_proc.start()
            time.sleep(0.5)  # 等待窗口初始化

            self.update_counter = 0.0

        def process(self, args, inputs):
            self.update_counter += self.mixer.delta_time
            if self.update_counter >= 1/30:
                self.update_counter = 0.0

                ch_x = cnts_nodes.auto_mono(inputs[0])[1][0] if isinstance(inputs[0], tuple) else None
                ch_y = cnts_nodes.auto_mono(inputs[1])[1][0] if isinstance(inputs[1], tuple) else None
                #print(ch_x == None)

                args['xy_mode'] = self.xy_mode_val.value   # 更新参数

                data = {'x': ch_x, 'y': ch_y, 'xy_mode': args['xy_mode'], 'colors':args['color']}
                try:
                    self.data_queue.put_nowait(data)
                except:
                    pass
            return []

        def unload(self):
            try:
                self.control_queue.put('STOP')
            except:
                pass
            if self.gui_proc.is_alive():
                self.gui_proc.join(timeout=2)
                if self.gui_proc.is_alive():
                    self.gui_proc.terminate()
            self.data_queue.close()
            self.control_queue.close()
    class sys_delay:
        inputs_type = [{'label':'输入','type':Union[(Audioframe, none)]}]
        outputs_type = [{'label':'输出','type':Audioframe}]
        args = [
            {'id':'none_data','label':'无数据时输出','default':(48000, [[0.0]*48000])}
        ]
        delay = True #节点无需考虑循环依赖直接作为无输入节点编译
        delay_data: Audioframe = (48000, [[0.0]*48000])
        def process(self, args, inputs):
            last_delay = self.delay_data
            if inputs[0] is none:
                self.delay_data = args['none_data']
            else:
                self.delay_data = inputs[0]
            return [last_delay]
        def __init__(self, mixer, local_node_data) -> None:
            pass
    class delay:
        inputs_type = [{'label': '输入', 'type': Audioframe}]
        outputs_type = [{'label': '输出', 'type': Audioframe}]
        args = [
            {'id': 'delay', 'label': '延迟时间(秒)', 'default': 0.5},
            {'id': 'wet',    'label': '湿声比例',     'default': 1.0},   # 1.0 = 纯延迟音, 0.0 = 直通
            {'id': 'dry',    'label': '干声比例',     'default': 0.0}
        ]

        def __init__(self, mixer, local_node_data):
            self.mixer = mixer
            a = local_node_data['args']
            self.delay_sec = a.get('delay', 0.5)
            self.wet = a.get('wet', 1.0)
            self.dry = a.get('dry', 0.0)
            self.buffer = numpy.zeros((0, 0), dtype=numpy.float32)          # 形状: (channels, buffer_size)
            self.write_pos = 0
            self.buffer_size = 0
            self.sample_rate = None
            self.channels = 0

        def _reallocate(self, sr, channels):
            """根据采样率和最大延迟时间重新分配环形缓冲区"""
            self.sample_rate = sr
            self.channels = channels
            # 最大延迟 + 额外余量，防止因帧对齐问题溢出
            self.buffer_size = int(sr * (self.delay_sec + 0.1)) + 1024
            self.buffer = numpy.zeros((channels, self.buffer_size), dtype=numpy.float32)
            self.write_pos = 0

        def process(self, args, inputs):
            audio = inputs[0]
            if audio is none or not isinstance(audio, tuple):
                # 无输入：返回静音帧，帧数由 delta_time 决定
                out_frames = max(1, int(self.mixer.delta_time * (self.sample_rate or 48000)))
                ch = self.channels if self.channels else 1
                return [(self.sample_rate or 48000, [ [0.0]*out_frames for _ in range(ch) ])]

            sr, channels_data = audio
            ch = len(channels_data)
            in_frames = len(channels_data[0]) if ch else 0

            # 采样率或声道数变化，重新分配缓冲区
            if sr != self.sample_rate or ch != self.channels:
                self._reallocate(sr, ch)

            if in_frames == 0:
                return [(sr, [ [0.0]*in_frames for _ in range(ch) ])]

            # 计算延迟样本数
            delay_samples = int(self.delay_sec * sr)

            # 输入写入环形缓冲区
            for i in range(in_frames):
                for c in range(ch):
                    self.buffer[c, self.write_pos] = channels_data[c][i]
                self.write_pos = (self.write_pos + 1) % self.buffer_size

            # 输出：从 (write_pos - delay_samples - in_frames) 开始读取 in_frames 个样本
            read_start = (self.write_pos - delay_samples - in_frames) % self.buffer_size
            out_channels = []
            for c in range(ch):
                if read_start + in_frames <= self.buffer_size:
                    out = self.buffer[c, read_start:read_start+in_frames].tolist()
                else:
                    part1 = self.buffer[c, read_start:]
                    part2 = self.buffer[c, :in_frames - len(part1)]
                    out = numpy.concatenate([part1, part2]).tolist()
                out_channels.append(out)

            # 干湿混合
            if self.dry > 0.0:
                for c in range(ch):
                    out_channels[c] = [ d * self.dry + w * self.wet for d, w in zip(channels_data[c], out_channels[c]) ]
            elif self.wet != 1.0:
                for c in range(ch):
                    out_channels[c] = [ s * self.wet for s in out_channels[c] ]

            return [(sr, out_channels)]
    class hard_resampler:
        inputs_type = [{'label': '输入', 'type': Audioframe}]
        outputs_type = [{'label': '输出', 'type': Audioframe}]
        args = [
            {'id':'sample_rate','label':'采样率','default':48000}
        ]
        def process(self, args, inputs):
            audioframe = inputs[0]
            new = (args['sample_rate'],[])
            for channel in audioframe[1]:
                scale = args['sample_rate']/audioframe[0]
                new[1].append([channel[min(round(sample/scale),len(channel)-1)] for sample in range(ceil(len(channel)*scale))])
            return [new]
        def __init__(self,mixer,local):
            pass
    @staticmethod
    def lowpass_filter(audioframe,slider) -> Audioframe:
        new = (audioframe[0],[])
        half_length = slider//2 #slider原为slider_length，本函数从cnts_nodes.lowpass中提出
        buffer = []
        for channel in audioframe:
            buffer.clear()
            Nchannel = []
            for channel in audioframe[1]:
                #new[1].append([sum(channel[sample-half_length:sample+half_length])/slider for sample in range(len(channel))])
                for sample in channel:
                    buffer.append(sample)
                    if len(buffer) > slider:
                        buffer.pop(0)
                    Nchannel.append(sum(buffer)/len(buffer))

            new[1].append(Nchannel)
        return new

    class lowpass:
        inputs_type = [{'label': '输入', 'type': Audioframe}]
        outputs_type = [{'label': '输出', 'type': Audioframe}]
        args = [
            {'id':'freq','label':'频率(Hz)','default':8000}
        ]
        def process(self, args, inputs) -> List[Audioframe,]:
            audioframe = inputs[0]
            #new = (args['sample_rate'],[])
            slider_length = round(audioframe[0]/args['freq'])
            return [cnts_nodes.lowpass_filter(audioframe,slider_length)]
        def __init__(self,mixer,local):
            pass
    class eq:
        inputs_type = [{'label': '输入', 'type': Audioframe}]
        outputs_type = [{'label': '输出', 'type': Audioframe}]
        args = [
            {'id': 'bands', 'label': '频段配置', 'default': [
                {'type': 'peak', 'freq': 1000, 'gain': 0, 'Q': 0.707}
            ]}
        ]

        def __init__(self, mixer, local_node_data):
            self.mixer = mixer
            self.bands = local_node_data['args'].get('bands', [])
            self.sample_rate = None
            self.coeffs = []            # 每个 band 的 (b0, b1, b2, a1, a2)
            self.states = []            # 形状: (channels, bands, 2)  对应 z1, z2

        def _calc_coeffs(self, sr):
            """根据当前采样率重新计算所有滤波器的系数"""
            self.coeffs.clear()
            for band in self.bands:
                f = band['freq']
                g = band.get('gain', 0)
                Q = band.get('Q', 0.707)
                t = band['type']
                omega = 2 * pi * f / sr
                cos_omega = cos(omega)
                sin_omega = sin(omega)
                A = 10 ** (g / 40)          # dB 增益转换到线性振幅

                if t == 'peak':
                    alpha = sin_omega / (2 * Q)
                    b0 = 1 + alpha * A
                    b1 = -2 * cos_omega
                    b2 = 1 - alpha * A
                    a0 = 1 + alpha / A
                    a1 = -2 * cos_omega
                    a2 = 1 - alpha / A
                elif t == 'lowshelf':
                    alpha = sin_omega / 2 * sqrt((A + 1/A) * (1/Q - 1) + 2)
                    beta = 2 * sqrt(A) * alpha
                    b0 = A * ((A+1) - (A-1)*cos_omega + beta)
                    b1 = 2 * A * ((A-1) - (A+1)*cos_omega)
                    b2 = A * ((A+1) - (A-1)*cos_omega - beta)
                    a0 = (A+1) + (A-1)*cos_omega + beta
                    a1 = -2 * ((A-1) + (A+1)*cos_omega)
                    a2 = (A+1) + (A-1)*cos_omega - beta
                elif t == 'highshelf':
                    alpha = sin_omega / 2 * sqrt((A + 1/A) * (1/Q - 1) + 2)
                    beta = 2 * sqrt(A) * alpha
                    b0 = A * ((A+1) + (A-1)*cos_omega + beta)
                    b1 = -2 * A * ((A-1) + (A+1)*cos_omega)
                    b2 = A * ((A+1) + (A-1)*cos_omega - beta)
                    a0 = (A+1) - (A-1)*cos_omega + beta
                    a1 = 2 * ((A-1) - (A+1)*cos_omega)
                    a2 = (A+1) - (A-1)*cos_omega - beta
                else:
                    # 默认直通
                    b0, b1, b2, a0, a1, a2 = 1, 0, 0, 1, 0, 0

                # 归一化系数
                b0 /= a0; b1 /= a0; b2 /= a0; a1 /= a0; a2 /= a0
                self.coeffs.append((b0, b1, b2, a1, a2))

        def _process_channel(self, ch_data, coeffs, z1, z2):
            x = numpy.asarray(ch_data, dtype=numpy.float32)
            for band_idx, (b0, b1, b2, a1, a2) in enumerate(coeffs):
                z1_prev = z1[band_idx]
                z2_prev = z2[band_idx]
                # 直接形式 II 转置计算
                w = numpy.zeros_like(x)
                w[0] = x[0] - a1 * z1_prev - a2 * z2_prev
                w[1] = x[1] - a1 * w[0] - a2 * z1_prev
                for n in range(2, len(x)):
                    w[n] = x[n] - a1 * w[n-1] - a2 * w[n-2]
                y = b0 * w + b1 * numpy.roll(w, 1) + b2 * numpy.roll(w, 2)
                y[0] = b0 * w[0] + b1 * z1_prev + b2 * z2_prev
                y[1] = b0 * w[1] + b1 * w[0] + b2 * z1_prev
                # 更新状态
                z1[band_idx] = w[-1]
                z2[band_idx] = w[-2] if len(w) > 1 else z1_prev
                x = y
            return x.tolist()

        def process(self, args, inputs):
            audio = inputs[0]
            if audio is none or not isinstance(audio, tuple):
                return [none]

            sr, channels_data = audio
            if not channels_data:
                return [(sr, [])]

            # 采样率变化时重新计算系数
            if sr != self.sample_rate or not self.coeffs:
                self._calc_coeffs(sr)
                self.sample_rate = sr

            num_channels = len(channels_data)
            # 初始化或调整状态数组
            if len(self.states) != num_channels:
                # 声道数变化，重置所有状态
                self.states = [[[0.0, 0.0] for _ in self.coeffs] for _ in range(num_channels)]

            # 对每个声道依次处理
            out_channels = []
            for ch_idx in range(num_channels):
                z1 = [state[0] for state in self.states[ch_idx]]
                z2 = [state[1] for state in self.states[ch_idx]]
                out = self._process_channel(channels_data[ch_idx], self.coeffs, z1, z2)
                out_channels.append(out)
                # 写回状态
                for b_idx in range(len(self.coeffs)):
                    self.states[ch_idx][b_idx][0] = z1[b_idx]
                    self.states[ch_idx][b_idx][1] = z2[b_idx]

            return [(sr, out_channels)]

        def unload(self):
            # 状态清空（若有）
            self.states.clear()
            self.coeffs.clear()

    '''@staticmethod
    def register(mixer,node): #标准cnts节点注册
        mixer.nodes_lib.append'''
class mixer:
    nodes_lib: dict
    #
    #配置
    nodes_config:list #单个node_config形如{'id':'0189abef','node':'cnts_nodes.volume','args':[0.75],'inputs':['0123abcd #0']}
    mixer_config:dict #                          id                节点类型            参数           输入指针指向节点id和输出端口号，空格可有可无
    hiber_data:dict
    running = False
    pause = False
    #
    #运行时数据
    nodes_sort: list
    id_nodes_sort: dict #优化性能
    nodes_object: dict
    results: list

    reference_sample_rate: int
    start_time = -1
    delta_time = -1
    last_frame_time = -1
    timer = -1
    def __init__(self):
        self.nodes_config = []
        self.nodes_sort = []
        self.id_nodes_sort = {}
        self.nodes_lib = {}
        self.nodes_object = {}
        self.hiber_data = {'#no_hiber_data#':'#no_hiber_data#'} #使用“#”是因为“#”作为指针指向节点与端口的分隔符，不可能有正常节点id中包含“#”井号
        self.mixer_config = {
            'runtime_type_check': True,
            'strict_compile_type_check': True,
            'forbid_dangling_pointer' : True,
            'forbid_invalid_node': True
        }
        for i in cnts_nodes.__dict__:
            if i not in intercept_attribute:
                self.nodes_lib['cnts_nodes.'+i] = cnts_nodes.__dict__[i]
                print('加载了节点 '+'cnts_nodes.'+i)
        self.reference_sample_rate = 48000
        
    def find_by_id(self,id):
        for i in self.nodes_config:
            if i['id'] == id:
                return i
        return None
    def get_node_inputs_type(self, id, sorted=False):
        if sorted:
            node = self.find_by_id_sort(id)
        else:
            node = self.find_by_id(id)
        if node is None:
            raise ValueError('节点 {} 不存在'.format(id))
        return self.nodes_lib[node['node']].inputs_type
    def get_node_outputs_type(self, id, sorted=False):
        if sorted:
            node = self.find_by_id_sort(id)
        else:
            node = self.find_by_id(id)
        if node is None:
            raise ValueError('节点 {} 不存在'.format(id))
        return self.nodes_lib[node['node']].outputs_type
    def find_by_id_sort(self,id): #优化性能
        if id in self.id_nodes_sort:
            return self.nodes_sort[self.id_nodes_sort[id]]
        else:
            return None
    def unload(self):
        hiber_data = {}
        for id in self.nodes_object:
            if hasattr(self.nodes_object[id],'unload') or hasattr(self.nodes_object[id],'resume'): #出狱数据保护目的，目前node对象必须同时具有卸载函数和恢复函数
                hiber_data[id] = self.nodes_object[id].unload()
        self.hiber_data = hiber_data #原子写防止hiber_data损坏
    def resume(self): #曾经叫resume_hiberdata，现在卸载装载事件与节点休眠结合为一个函数
        for i in self.hiber_data:
            self.nodes_object[id].resume(id)
    def compile(self):
        self.unload()
        self.nodes_sort.clear()
        self.nodes_object.clear()
        
        nodes = copy.deepcopy(self.nodes_config)
        
        def recursion(node,buffer):
            node = self.find_by_id(node)
            if node == None:
                return
            if hasattr(self.nodes_lib[node['node']],'delay') and self.nodes_lib[node['node']].delay == True:
                return
            for i in range(len(node['inputs'])):
                get_id = parse_input_pointer(node['inputs'][i])[0]
                if get_id != None:
                    if self.find_by_id(get_id) == None:
                        if self.mixer_config['forbid_dangling_pointer']:
                            raise Exception('节点 {} 的输入 #{} 为悬空指针'.format(node['id'],i))
                        warnings.warn('节点 {} 的输入 #{} 为悬空指针'.format(node['id'],i))
                    else:
                        if self.find_by_id(get_id) in buffer:
                            buffer.append(self.find_by_id(get_id))
                            raise ValueError('节点 {} 的输入 #{} 存在循环依赖, 依赖路径为{}'.format(node['id'],i,buffer))
                        else:
                            buffer = buffer.copy()
                            buffer.append(get_id)
                            recursion(get_id, buffer)
        buffer = []
        for i in nodes: #解决循环依赖
            buffer.clear()
            recursion(i, buffer)
        
        while len(nodes) > 0:
            flag_while = False
            for i in range(len(nodes)):
                flag = True
                for j in range(len(nodes[i].get('inputs',[]))):
                    get_id, get_port = parse_input_pointer(nodes[i]['inputs'][j])
                    if get_id != None and get_port != None:
                        if self.find_by_id(get_id) not in self.nodes_sort:
                            #if (self.find_by_id(get_id) in nodes) and not (get_port >= len(self.get_node_outputs_type(get_id))): #不处理悬空指针或数量不固定输出节点
                            if self.find_by_id(get_id) in nodes:
                                flag = False
                                break
                        get_node = self.find_by_id(get_id)
                        if get_node != None:
                            if get_node['node'] not in self.nodes_lib:
                                if self.mixer_config['forbid_invalid_node']:
                                    raise Exception('无效节点 '+get_node['id'])
                                warnings.warn('无效节点 '+get_node['id'])
                            elif get_port < len(self.get_node_outputs_type(get_id)):
                                if not (is_type_compatible(self.get_node_outputs_type(get_id)[get_port]['type'], self.get_node_inputs_type(nodes[i]['id'])[j]['type']) or self.get_node_inputs_type(nodes[i]['id'])[j]['type'] == multi or self.get_node_outputs_type(get_id)[get_port]['type'] == multi):
                                    if self.mixer_config['strict_compile_type_check']:
                                        raise TypeError('节点 {} 的输入 #{} 类型 {} 与节点 {} 的输出 #{} 类型 {} 不匹配'.format(nodes[i]['id'],j,self.get_node_inputs_type(nodes[i]['id'])[j]['type'],get_id,get_port,self.get_node_outputs_type(get_id)[get_port]['type']))
                                    else:
                                        warnings.warn('节点 {} 的输入 #{} 类型 {} 与节点 {} 的输出 #{} 类型 {} 不匹配'.format(nodes[i]['id'],j,self.get_node_inputs_type(nodes[i]['id'])[j]['type'],get_id,get_port,self.get_node_outputs_type(get_id)[get_port]['type']))
                if flag: #移入已排序列表
                    node = nodes.pop(i)
                    self.nodes_sort.append(node)
                    #print(self.nodes_lib[node['node']])
                    self.nodes_object[node['id']] = self.nodes_lib[node['node']](self, node)
                    flag_while = True
                    break
            if not flag_while:
                raise ValueError('未知的无法继续解析')
        self.id_nodes_sort.clear()
        for i in range(len(self.nodes_sort)):
            self.id_nodes_sort[self.nodes_sort[i]['id']] = i
        self.resume()
    def process(self):
        self.results = [none for i in range(len(self.nodes_sort))]
        for node_index in range(len(self.nodes_sort)):
            node = self.nodes_sort[node_index]
            inputs = []
            if node['node'] not in self.nodes_lib:
                self.results[node_index] = invalid_node(node)
                continue
            for input_pointer in node.get('inputs',[]):
                get_id, get_port = parse_input_pointer(input_pointer)
                if get_id == None or get_port == None:
                    inputs.append(none())
                else:
                    if get_id not in self.id_nodes_sort or get_port >= len(self.results[self.id_nodes_sort[get_id]]):
                        inputs.append(undefined(input_pointer))
                    else:
                        node_output = self.results[self.id_nodes_sort[get_id]]
                        '''if node_output == None:
                            inputs.append(invalid_output)
                        elif type(node_output) == error:
                            inputs.append(node_output)
                        else:'''
                        if type(node_output) in (error,none):
                            inputs.append(node_output)
                        else:
                            try:
                                inputs.append(node_output[get_port])
                            except Exception:
                                inputs.append(invalid_output(node_output))
                                print(self.results)
            returning = error(Exception())
            try:
                #if node['id'] == '0003':
                #    print(inputs)
                returning = self.nodes_object[node['id']].process(node.get('args',{}), inputs)
            except Exception as err:
                self.results[node_index] = error(err)
                traceback.print_exc()
                if self.mixer_config['runtime_type_check']:
                    raise RuntimeError('节点崩溃输出的占位符自然是不可能通过运行时类型检查的=)')
            if self.mixer_config['runtime_type_check']:
                type_hints = self.nodes_lib[node['node']].outputs_type
                #if isinstance(returning,Iterable) and isinstance(returning,Sized):
                if isinstance(returning,list):
                    is_multi = False
                    if len(type_hints) > 0:
                        if type_hints[-1]['type'] == multi:
                            is_multi = True
                    if is_multi:
                        if len(returning) < len(type_hints)-1:
                            raise RuntimeError('运行时类型检查发现 节点 {} 输出错误: 输出数量为{}, 类型注释标注此可变输出数量节点的输出数量至少为{}'.format(node['id'],len(returning),len(type_hints)-1))
                    else:
                        if len(returning) != len(type_hints):
                            raise RuntimeError('运行时类型检查发现 节点 {} 输出错误: 实际输出数量为{}, 类型注释标注输出数量必须为{}'.format(node['id'],len(returning),len(type_hints)))
                    for i in range(len(returning)):
                        #if i > 
                        #el
                        if (i>len(type_hints) and type_hints[-1]['type'] != multi):
                            if not is_type_compatible(returning[i],type_hints[i]['type']):
                                #print(returning[i])
                                raise RuntimeError('运行时类型检查发现 节点 {} 输出错误: 节点输出类型为{}, 应为{}'.format(node['id'],type(returning[i]),self.nodes_lib[node['node']].outputs_type[i]['type']))
            self.results[node_index] = returning
                

    def run(self):
        self.running = True
        self.start_time = time.perf_counter()#time.time() #time.perf_counter()
        self.last_frame_time = self.start_time
        self.timer = 0.0
        self.accumulator = 0.0
        while self.running:
            self.t_start = time.perf_counter()#time.time() #time.perf_counter()
            self.elapsed = self.t_start - self.last_frame_time
            if self.elapsed < 0.01:
                time.sleep(0.0005)
                continue
            self.accumulator += self.elapsed*self.reference_sample_rate
            new_frames = int(self.accumulator)
            new_frames = max(64,min(new_frames,3276700))
            self.accumulator -= new_frames
            self.delta_time = new_frames/self.reference_sample_rate
            self.timer += self.delta_time
            if not self.pause:
                self.process()
            
            self.last_frame_time = self.t_start
            #print(self.timer)

    def stop(self):
        self.running = False
        self.unload()
    def tog_pause(self):
        self.pause = not self.pause
            
def main():
    mix = mixer()
    time.sleep(0.2)
    '''mix.nodes_config = [
        {'id':'0002','node':'cnts_nodes.audio_player','args':{
            'audio_file': 'c:\\Users\\NivSU\\Desktop\\风靡全球的金曲《Aloha Heja He 》优美的旋律，动感的节奏，好听.wav',          # 音频文件路径（WAV）
            'audio_data': (8000, [[0,0.25,0.5,0.75,1,0.75,0.5,0.25,0,-0.25,-0.5,-0.75,-1,-0.75,-0.5,-0.25]*256]),
            'loop': True
            }, 'inputs':[]},
        #{'id':'0000','node':'cnts_nodes.console_stdout','args':{'device':''}, 'inputs':['0001#0']},
        {'id':'0001','node':'cnts_nodes.volume','args':{'volume':0.5}, 'inputs':['0002#0']},
        {'id':'0003','node':'cnts_nodes.easy_oscilloscope','args':default_args(cnts_nodes.easy_oscilloscope.args), 'inputs':['0001#0','0002#0']}, #'inputs':['0001#0',None]
        {'id':'0004','node':'cnts_nodes.device_output','args':{'device':None, 'latency': 'high'},'inputs':['0002#0']}
        
    ]'''
    mix.nodes_config = [
        {'id':'0002','node':'cnts_nodes.audio_player','args':{
            #'audio_file': 'D:\\Users\\NivSU\\Desktop\\风靡全球的金曲《Aloha Heja He 》优美的旋律，动感的节奏，好听.wav',          # 音频文件路径（WAV）

            #'audio_file': "D:/Users/NivSU/Desktop/Eagles_-_01_-_Hotel_California_01.wav", #C:/Users/NivSU/Desktop/Eagles_-_01_-_Hotel_California_01.wav #D:\\虚拟声卡录音\\音乐\\
            #'audio_file': 'C:\\Users\\NivSU\\Music\\虚拟声卡录音\\音乐\\ぺぽよ,初音ミク - 拝啓.wav',
            'audio_file': 'ラブリーサマーちゃん - あなたは煙草　私はシャボン (你是烟草 我是泡沫)_01.wav',
            'audio_data': None,
            'loop': True
            }, 'inputs':[]},
        {'id':'0001','node':'cnts_nodes.stereo_spilt','args':default_args(cnts_nodes.easy_oscilloscope.args), 'inputs':['0005#0']},
        {'id':'0003','node':'cnts_nodes.easy_oscilloscope','args':default_args(cnts_nodes.easy_oscilloscope.args), 'inputs':['0001#0','0001#1']},# [None,'0001#1'] #'inputs':['0001#0',None]
        {'id':'0004','node':'cnts_nodes.device_output','args':{'device':None, 'latency': 'low'},'inputs':['0005#0']},
        #{'id':'0005','node':'cnts_nodes.device_input','args':{'device':None, 'latency': 'high', 'channels':2}}, #通道数大于2会导致延迟（帧长度）爆高，这应该是驱动/库级别的问题
        #{'id':'0005','node':'cnts_nodes.passer','inputs':['0002#0']},
        #{'id':'0005','node':'cnts_nodes.hard_resampler','args':{'sample_rate':8000},'inputs':['0002#0']},
        #{'id':'0005','node':'cnts_nodes.lowpass','args':{'freq':4000},'inputs':['0002#0']},
        {'id':'0005','node':'cnts_nodes.eq','args':{'bands':[
            #{'type': 'lowshelf', 'freq': 500, 'gain': -60, 'Q': 0.707},
            #{'type': 'highshelf', 'freq': 60, 'gain': -6, 'Q': 0.707},
            ]},'inputs':['0002#0']},
    ]
    #time.sleep(0.2)
    mix.compile()
    #time.sleep(0.2)
    print(mix.nodes_sort)
    #time.sleep(0.2)
    print()
    threading.Thread(target=mix.run).start()
    time.sleep(1)
    while True:
        try:
            input_ = input('MixerShell💲 ')
            if input_ == 'exit': #>exit
                break
            exec(input_)
        except EOFError as EOFe:
            traceback.print_exc()

        except KeyboardInterrupt as ctrlC:
            traceback.print_exc()
        except Exception as error:
            traceback.print_exc()

if __name__ == '__main__':
    main()