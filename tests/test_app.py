"""端到端测试：先分后合、补记后放行、冲突退回、输入校验。"""
import os
import sys
import tempfile

os.environ["DATABASE_PATH"] = os.path.join(tempfile.mkdtemp(prefix="seedcheck-"), "test.db")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from app import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as c:
        yield c


def new_case(client, name="测试单"):
    r = client.post("/cases", data={"name": name})
    assert r.status_code == 302
    return int(r.headers["Location"].rstrip("/").split("/")[-1])


def set_bags(client, cid, bags):
    data = {}
    for i, (t, w) in enumerate(bags, start=1):
        data[f"total_{i}"] = t
        data[f"wrong_{i}"] = w
    return client.post(f"/case/{cid}/bags", data=data, follow_redirects=True)


def add_op(client, cid, src, dst, amount):
    return client.post(
        f"/case/{cid}/ops",
        data={"src": src, "dst": dst, "amount": amount},
        follow_redirects=True,
    )


def measure(client, cid, step, bag, wrong):
    return client.post(
        f"/case/{cid}/measure",
        data={"after_step": step, "bag": bag, "wrong": wrong},
        follow_redirects=True,
    )


def results(client, cid):
    r = client.get(f"/case/{cid}/results.json")
    assert r.status_code == 200
    return r.get_json()["results"]


def test_index_and_create_case(client):
    assert client.get("/").status_code == 200
    cid = new_case(client, "3号货架")
    r = client.get(f"/case/{cid}")
    assert r.status_code == 200
    assert "3号货架" in r.get_data(as_text=True)


def test_split_then_merge(client):
    """先分后合：1号分入2、3号，再全部合入4号，错种应全部确定在4号。"""
    cid = new_case(client, "先分后合")
    set_bags(client, cid, [(100, 10), (0, 0), (0, 0), (0, 0)])
    for src, dst, n in [(1, 2, 50), (1, 3, 50), (2, 4, 50), (3, 4, 50)]:
        r = add_op(client, cid, src, dst, n)
        assert "已登记" in r.get_data(as_text=True)
    rows = results(client, cid)
    by_bag = {r["bag"]: r for r in rows}
    assert (by_bag[4]["min_wrong"], by_bag[4]["max_wrong"]) == (10, 10)
    for b in (1, 2, 3):
        assert (by_bag[b]["min_wrong"], by_bag[b]["max_wrong"]) == (0, 0)
        assert by_bag[b]["releasable"]
    assert not by_bag[4]["releasable"]
    assert rows[0]["bag"] == 4 and rows[0]["priority"] == 1  # 4号嫌疑最大排第一
    html = client.get(f"/case/{cid}").get_data(as_text=True)
    assert "可放行" in html and "待复查" in html


def test_measure_then_release(client):
    """补记后放行：部分倒袋后两袋都有嫌疑，补记 1 号无误后 1 号放行。"""
    cid = new_case(client, "补记后放行")
    set_bags(client, cid, [(100, 10), (0, 0)])
    add_op(client, cid, 1, 2, 30)
    by_bag = {r["bag"]: r for r in results(client, cid)}
    assert not by_bag[1]["releasable"] and not by_bag[2]["releasable"]
    r = measure(client, cid, 1, 1, 0)
    assert "已补记" in r.get_data(as_text=True)
    by_bag = {r["bag"]: r for r in results(client, cid)}
    assert (by_bag[1]["min_wrong"], by_bag[1]["max_wrong"]) == (0, 0)
    assert by_bag[1]["releasable"]  # 上限为 0 → 放行
    assert (by_bag[2]["min_wrong"], by_bag[2]["max_wrong"]) == (10, 10)
    assert not by_bag[2]["releasable"]


def test_conflicting_measure_rejected(client):
    """冲突退回：与初始数据或已接受补记矛盾的补记被退回，原结果不变。"""
    cid = new_case(client, "冲突退回")
    set_bags(client, cid, [(100, 10), (0, 0)])
    add_op(client, cid, 1, 2, 30)
    measure(client, cid, 1, 1, 0)  # 已接受：第1步后1号错种=0
    before = results(client, cid)
    # 与已接受补记冲突（2号必然是10）
    r = measure(client, cid, 1, 2, 3)
    assert "相抵触" in r.get_data(as_text=True)
    # 与初始数据冲突（初始1号就是10）
    r = measure(client, cid, 0, 1, 5)
    assert "相抵触" in r.get_data(as_text=True)
    # 超出该袋当时总粒数
    r = measure(client, cid, 1, 2, 31)
    assert "不可能是 31" in r.get_data(as_text=True)
    assert results(client, cid) == before  # 原结果保持不变
    # 一致的补记仍可接受
    r = measure(client, cid, 1, 2, 10)
    assert "已补记" in r.get_data(as_text=True)


def test_op_validation(client):
    cid = new_case(client, "倒袋校验")
    set_bags(client, cid, [(10, 2), (0, 0)])
    r = add_op(client, cid, 1, 2, 11)
    assert "倒不出" in r.get_data(as_text=True)  # 超过现有粒数
    r = add_op(client, cid, 1, 1, 5)
    assert "不能相同" in r.get_data(as_text=True)  # 自倒自
    r = add_op(client, cid, 1, 2, 0)
    assert "不能小于 1" in r.get_data(as_text=True)  # 倒 0 粒
    assert results(client, cid)  # 非法倒袋均未生效
    r = add_op(client, cid, 1, 2, 10)
    assert "已登记" in r.get_data(as_text=True)
    r = add_op(client, cid, 1, 2, 1)
    assert "倒不出" in r.get_data(as_text=True)  # 已倒空


def test_bag_validation_and_lock(client):
    cid = new_case(client, "袋子校验")
    r = set_bags(client, cid, [(10, 11)])  # 错种超过总数
    assert "不能超过总粒数" in r.get_data(as_text=True)
    # 袋号不连续（只填第1、3袋）
    r = client.post(
        f"/case/{cid}/bags",
        data={"total_1": 10, "wrong_1": 1, "total_3": 5, "wrong_3": 0},
        follow_redirects=True,
    )
    assert "连续填写" in r.get_data(as_text=True)
    set_bags(client, cid, [(10, 2), (5, 0)])
    add_op(client, cid, 1, 2, 3)
    r = set_bags(client, cid, [(10, 2), (5, 0)])  # 有倒袋记录后锁定
    assert "已锁定" in r.get_data(as_text=True)


def test_reset_case(client):
    cid = new_case(client, "重置")
    set_bags(client, cid, [(10, 2), (0, 0)])
    add_op(client, cid, 1, 2, 5)
    r = client.post(f"/case/{cid}/reset", follow_redirects=True)
    assert "已清空" in r.get_data(as_text=True)
    assert results(client, cid) == []


# ---------------- 交班说明 ----------------

def explain(client, cid, bag, v=None):
    url = f"/case/{cid}/explain/{bag}"
    if v is not None:
        url += f"?v={v}"
    return client.get(url)


def test_explain_entry_and_two_splits(client):
    """核对页有入口；待复查袋打开后给出干净/有错两种分法并标出最少分歧步。"""
    cid = new_case(client, "交班说明")
    set_bags(client, cid, [(100, 10), (0, 0)])
    add_op(client, cid, 1, 2, 30)
    page = client.get(f"/case/{cid}").get_data(as_text=True)
    assert f"/case/{cid}/explain/2" in page
    assert "为什么还不能放行" in page
    r = explain(client, cid, 2)
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "两种都满足整单倒袋和清点记录" in html
    assert "分法 A" in html and "分法 B" in html
    assert "最少分歧" in html and "不同" in html
    # 分歧步号被标出
    assert "第 1 步" in html


def test_explain_determined_conclusions(client):
    """已确定干净/有错的袋直接显示结论，不出现两种分法。"""
    cid = new_case(client, "唯一结论")
    set_bags(client, cid, [(100, 10), (0, 0)])
    add_op(client, cid, 1, 2, 30)
    measure(client, cid, 1, 1, 0)  # 1 号干净，2 号确定有错
    html1 = explain(client, cid, 1).get_data(as_text=True)
    assert "已确定干净，可以放行" in html1 and "分法 A" not in html1
    html2 = explain(client, cid, 2).get_data(as_text=True)
    assert "已确定有错种，不能放行" in html2 and "分法 A" not in html2


def test_explain_stale_after_case_change(client):
    """核算期间核对单改动：带旧版本号打开只提示重新查看，不显示旧分法。"""
    cid = new_case(client, "单据改动")
    set_bags(client, cid, [(100, 10), (0, 0)])
    add_op(client, cid, 1, 2, 30)
    old = client.get(f"/case/{cid}/version.json").get_json()["version"]
    # 先打开一次：正常显示两种分法
    assert "分法 A" in explain(client, cid, 2).get_data(as_text=True)
    # 核对单被改动（再登记一次倒袋），版本号变化
    add_op(client, cid, 1, 2, 10)
    new = client.get(f"/case/{cid}/version.json").get_json()["version"]
    assert new != old
    # 带旧版本号：只提示重新查看，不显示旧分法
    stale_html = explain(client, cid, 2, v=old).get_data(as_text=True)
    assert "核对单已改动，请重新查看" in stale_html
    assert "分法 A" not in stale_html and "分法 B" not in stale_html
    assert old in stale_html and new in stale_html
    # 不带版本号（重新查看）：按最新单据正常显示
    fresh_html = explain(client, cid, 2).get_data(as_text=True)
    assert "分法 A" in fresh_html and "请重新查看" not in fresh_html
    # 补记也会改变版本
    v2 = new
    measure(client, cid, 2, 2, 0)
    assert client.get(f"/case/{cid}/version.json").get_json()["version"] != v2


def test_explain_links_carry_version(client):
    """核对页上的交班说明链接携带当前版本号，供服务端判定过期。"""
    cid = new_case(client, "链接版本")
    set_bags(client, cid, [(10, 2), (0, 0)])
    add_op(client, cid, 1, 2, 5)
    version = client.get(f"/case/{cid}/version.json").get_json()["version"]
    html = client.get(f"/case/{cid}").get_data(as_text=True)
    assert f"v={version}" in html


def test_explain_unknown_bag_404(client):
    cid = new_case(client, "404")
    set_bags(client, cid, [(10, 2)])
    assert explain(client, cid, 99).status_code == 404
