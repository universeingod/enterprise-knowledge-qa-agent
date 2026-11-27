import sys
from kb_agent.ingestion import build_index, ingest_file, delete_doc
from kb_agent.generation import ask
import uuid
import logging
from kb_agent.logging_conf import setup_logging
setup_logging()      # 配置生效
logger = logging.getLogger(__name__)

def main() -> None:
    if len(sys.argv) < 2:
        print('用法：python run.py build  或  python run.py ask "问题"')
        return
    cmd = sys.argv[1]
    try:
        if cmd == "build":
            n = build_index()
            print(f"入库 {n} 块")

        elif cmd == "ask":
            query = " ".join(sys.argv[2:])
            if not query:
                print('ask 后面要跟问题，例如：python run.py ask "退货政策是什么"')
                return
            rid = uuid.uuid4().hex[:8]
            logging.info(f"{rid} 收到问题：{query[:20]}...")

            answer, sources = ask(query)
            print(answer)
            print("\n--- 来源页码 ---")
            for s in sources:
                print(f"《{s['doc']}》第 {s['page']} 页")

            logger.info(f"{rid} 完成")

        elif cmd == "ingest":
            if len(sys.argv) < 3:
                print('ingest 后面要跟文件路径，例如：python run.py ingest data/docs/新文档.pdf')
                return
            n = ingest_file(sys.argv[2])
            print(f"入库 {n} 块")

        elif cmd == "delete":
            if len(sys.argv) < 3:
                print('delete 后面要跟文档名，例如：python run.py delete 旧文档.pdf')
                return
            delete_doc(sys.argv[2])
            print(f"已删除 {sys.argv[2]}")
        else:
            print(f"未知命令：{cmd}，只支持 build 和 ask")
    except Exception as e:
        logger.error(f"操作失败: {e}")

if __name__ == "__main__":
    main()