import argparse
import json
import sys
from analyzer import obter_dados_ativos, executar_backtest


def main():
    parser = argparse.ArgumentParser(
        description="Analisador de sinais e indicadores tecnicos (SMA, RSI e backtest)."
    )
    parser.add_argument("-s", "--simbolo", default="BTC-USD", help="Simbolo do ativo (padrao: BTC-USD)")
    parser.add_argument("-p", "--periodo", default="6mo", help="Periodo historico (padrao: 6mo)")
    parser.add_argument("--rapida", type=int, default=9, help="Janela da media movel rapida (padrao: 9)")
    parser.add_argument("--lenta", type=int, default=21, help="Janela da media movel lenta (padrao: 21)")
    parser.add_argument("--rsi", type=int, default=14, help="Janela do RSI (padrao: 14)")
    parser.add_argument("--simulado", action="store_true", help="Forcar uso de serie historica local")
    args = parser.parse_args()

    try:
        df, fonte = obter_dados_ativos(args.simbolo, args.periodo, usar_simulado=args.simulado)
        res = executar_backtest(
            df,
            media_rapida=args.rapida,
            media_lenta=args.lenta,
            janela_rsi=args.rsi,
        )
        saida = {
            "simbolo": args.simbolo,
            "fonte_dados": fonte,
            **res,
        }
        print(json.dumps(saida, indent=2, ensure_ascii=False))
    except Exception as erro:
        print(f"[ERRO] {erro}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
