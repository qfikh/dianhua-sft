import redis
import json
from redis.sentinel import Sentinel

# ==================== Redis 配置 ====================
# 环境切换开关（见下方 REDIS_MODE）：sit_stage → 单节点 Redis；prod → 哨兵模式 Redis
# 两种环境的配置都保留在下面，部署到哪个环境只改 REDIS_MODE 这一行即可
# 密码：单节点与哨兵各自独立配置，见下面两个配置块

# —— 单节点模式（sit、stage环境下的配置）——
SINGLE_REDIS_HOST = "172.16.254.35"
SINGLE_REDIS_PORT = 6389
SINGLE_REDIS_DB = 0
SINGLE_REDIS_PASSWORD = '7NPsnsXmm8KnzxVD!@99'

# —— 哨兵模式（生产环境的配置）——
SENTINEL_REDIS_MASTER = "mymaster"
SENTINEL_REDIS_NODES = [
    ("172.16.254.35", 26381),
    ("172.16.254.36", 26382),
    ("172.16.254.36", 26383),
]
SENTINEL_REDIS_PASSWORD = '7NPsnsXmm8KnzxVD!@26'
SENTINEL_REDIS_DB = 0


# 环境开关：sit_stage → 单节点；prod → 哨兵
REDIS_MODE = "prod"  # "sit_stage" "prod"  # todo 切换环境时改这里

# 全局连接池（惰性初始化）
_pool = None
_client = None

def _get_client():
    global _pool, _client
    if _client is None:
        if REDIS_MODE == "sit_stage":
            # 单节点直连（sit / stage 环境）：host/port/密码/逻辑库来自上面的单节点配置块
            _pool = redis.ConnectionPool(
                host=SINGLE_REDIS_HOST,
                port=SINGLE_REDIS_PORT,
                password=SINGLE_REDIS_PASSWORD,
                db=SINGLE_REDIS_DB,
                decode_responses=True,
                max_connections=20,
                socket_timeout=2,
            )
            _client = redis.Redis(connection_pool=_pool)
            print(f"[Redis] 单节点模式 host={SINGLE_REDIS_HOST}:{SINGLE_REDIS_PORT} db={SINGLE_REDIS_DB}")
            return _client

        # 哨兵模式：通过 Sentinel 找到当前 master，master_for 内部会维护独立连接池，
        # 主节点故障切换后会自动重新寻主，业务代码无感知
        sentinel_kwargs = {"socket_timeout": 2}
        # 只有哨兵配置了密码才带 password，否则连哨兵会 AUTH 失败
        if globals().get("SENTINEL_REDIS_PASSWORD"):
            sentinel_kwargs["password"] = SENTINEL_REDIS_PASSWORD
        sentinel = Sentinel(
            SENTINEL_REDIS_NODES,
            socket_timeout=2,
            password=SENTINEL_REDIS_PASSWORD,
            sentinel_kwargs=sentinel_kwargs,
        )
        _client = sentinel.master_for(
            SENTINEL_REDIS_MASTER,
            db=SENTINEL_REDIS_DB,
            password=SENTINEL_REDIS_PASSWORD,
            decode_responses=True,
            max_connections=20,
        )
        _pool = _client.connection_pool  # 保留池引用，便于调试/统计
        print(f"[Redis] 哨兵模式 master={SENTINEL_REDIS_MASTER} nodes={SENTINEL_REDIS_NODES} db={SENTINEL_REDIS_DB}")
    return _client


def redis_get(key):
    """查询 Redis，返回字符串值，不存在返回 None"""
    try:
        value = _get_client().get(key)
        return value
    except Exception as e:
        print(f"[Redis GET] key={key} 失败: {e}")
        return None


def redis_set(key, value, ex=None):
    """写入 Redis，ex 为过期时间（秒）"""
    try:
        _get_client().set(key, value, ex=ex)
    except Exception as e:
        print(f"[Redis SET] key={key} 失败: {e}")


def redis_incr(key, ex=None):
    """原子自增 1 并返回自增后的值（key 不存在视为 0）；ex 为过期时间（秒），失败返回 None"""
    try:
        client = _get_client()
        value = client.incr(key)
        if ex:
            client.expire(key, ex)  # 顺带续期，避免 key 永久堆积
        return value
    except Exception as e:
        print(f"[Redis INCR] key={key} 失败: {e}")
        return None


def redis_lpush(key, value, max_len=5, ex=1800):
    """向列表左侧推入值，超过 max_len 则截断，ex 为过期时间（秒）"""
    try:
        client = _get_client()
        client.lpush(key, value)
        client.ltrim(key, 0, max_len - 1)
        client.expire(key, ex)
    except Exception as e:
        print(f"[Redis LPUSH] key={key} 失败: {e}")


def redis_lrange(key, start=0, end=-1):
    """获取列表内容，返回字符串列表"""
    try:
        return _get_client().lrange(key, start, end)
    except Exception as e:
        print(f"[Redis LRANGE] key={key} 失败: {e}")
        return []


if __name__ == "__main__":
    # 测试连接
    redis_set("test_key", "hello_redis", ex=60)
    print(f"GET test_key: {redis_get('test_key')}")

    # 测试列表操作
    test_list_key = "test_list"
    for item in ["嗯嗯。", "好的。", "收到。"]:
        redis_lpush(test_list_key, item, max_len=5, ex=60)
    print(f"LRANGE test_list: {redis_lrange(test_list_key)}")
