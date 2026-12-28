"""Entry point: python app.py [--tunnel gradio|cloudflare|both] [--no-share] [--password PW] [--port 7860]"""
import argparse

from vbr.ui import launch

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="影片自動去背工具")
    ap.add_argument("--no-share", action="store_true", help="不產生公開連結")
    ap.add_argument("--tunnel", choices=["gradio", "cloudflare", "both"], default="gradio",
                    help="公開連線通道（手機不穩時可選 cloudflare）")
    ap.add_argument("--password", default=None, help="設定登入密碼（帳號為 user）")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    launch(share=not args.no_share, password=args.password, port=args.port, debug=args.debug, tunnel=args.tunnel)
