# C14 no Colab

O pacote contém as leis de seleção, geometria e fatores harmônicos prontos, sem contagens observadas. São 12 partes numeradas de 0 a 11. Cada uma contém 144 céus, 24 por nível. Começar por 11, depois 10 e 9. As partes 0 a 8 estão em execução local. Usar CPU Linux. A pasta de saída deve ser persistente para retomada.

```python
!pip -q install healpy
!unzip -o c14_colab.zip -d /content/c14
!python /content/c14/c14_lote.py --somente-lote --jobs 2 --partes 11 10 9 --saida /content/drive/MyDrive/c14_lote
```

Repetir o comando pula arquivos finalizados. Para dividir em instâncias, usar um número distinto após --partes em cada uma. O código usa um processo por job. Devolver os .npz da pasta c14_lote para saidas/c14/lote na raiz do projeto, sem substituir arquivos locais. Cada arquivo contém semente, f_NL, contagens agregadas por campanha e pixel de 32 e dois cenários de seeing no bin 1. Nenhum ajuste, gráfico ou dado observado é necessário. A análise e a validação dos arquivos serão feitas localmente.
