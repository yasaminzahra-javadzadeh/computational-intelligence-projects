import tkinter as tk
from tkinter import messagebox
import threading
import time

EMPTY, BLACK, WHITE = 0, -1, 1

POS = [
 [100,-20,10,5,5,10,-20,100],
 [-20,-50,-2,-2,-2,-2,-50,-20],
 [10,-2,-1,-1,-1,-1,-2,10],
 [5,-2,-1,-1,-1,-1,-2,5],
 [5,-2,-1,-1,-1,-1,-2,5],
 [10,-2,-1,-1,-1,-1,-2,10],
 [-20,-50,-2,-2,-2,-2,-50,-20],
 [100,-20,10,5,5,10,-20,100],
]

def initial_board():
    b=[[EMPTY]*8 for _ in range(8)]
    b[3][3]=b[4][4]=WHITE; b[3][4]=b[4][3]=BLACK
    return b

def valid_moves(board, player):
    dirs=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    moves=set()
    for x in range(8):
        for y in range(8):
            if board[x][y]!=EMPTY: continue
            for dx,dy in dirs:
                nx,ny=x+dx,y+dy; found=False
                while 0<=nx<8 and 0<=ny<8:
                    if board[nx][ny]==-player: found=True
                    elif board[nx][ny]==player and found:
                        moves.add((x,y)); break
                    else: break
                    nx+=dx; ny+=dy
    return list(moves)

def apply_move(board, move, player):
    x,y=move
    nb=[r[:] for r in board]; nb[x][y]=player
    dirs=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    for dx,dy in dirs:
        nx,ny=x+dx,y+dy; path=[]
        while 0<=nx<8 and 0<=ny<8:
            if nb[nx][ny]==-player: path.append((nx,ny))
            elif nb[nx][ny]==player:
                for a,b in path: nb[a][b]=player
                break
            else: break
            nx+=dx; ny+=dy
    return nb

def game_over(board):
    return not valid_moves(board, BLACK) and not valid_moves(board, WHITE)

def evaluate(board, player):
    pos=0; pc=oc=0
    for i in range(8):
        for j in range(8):
            c=board[i][j]
            if c==player: pos+=POS[i][j]; pc+=1
            elif c==-player: pos-=POS[i][j]; oc+=1
    parity = 0
    if pc+oc>0: parity = 100*(pc-oc)/(pc+oc)
    moves_p = len(valid_moves(board, player)); moves_o = len(valid_moves(board, -player))
    mobility = 0
    if moves_p + moves_o > 0: mobility = 100*(moves_p - moves_o)/(moves_p + moves_o)
    return pos*1.0 + parity*8.0 + mobility*4.0

def minimax_ab(board, depth, alpha, beta, maximizing, player):
    if depth==0 or game_over(board): return evaluate(board, player), None
    cur = player if maximizing else -player
    moves = valid_moves(board, cur)
    if not moves:
        return minimax_ab(board, depth, alpha, beta, not maximizing, player)
    best_move=None
    if maximizing:
        val = -1e9
        for m in moves:
            nb = apply_move(board, m, cur)
            v,_ = minimax_ab(nb, depth-1, alpha, beta, False, player)
            if v>val: val=v; best_move=m
            alpha = max(alpha, v)
            if beta<=alpha: break
        return val, best_move
    else:
        val = 1e9
        for m in moves:
            nb = apply_move(board, m, cur)
            v,_ = minimax_ab(nb, depth-1, alpha, beta, True, player)
            if v<val: val=v; best_move=m
            beta = min(beta, v)
            if beta<=alpha: break
        return val, best_move

class SimpleOthello:
    def __init__(self, root):
        self.root=root; root.title("Othello ")
        self.board=initial_board()
        self.turn=WHITE 
        self.ai_player= BLACK 
        self.ai_depth=3
        self.ai_thinking=False
        self.buttons=[[None]*8 for _ in range(8)]
        f=tk.Frame(root); f.pack()
        for i in range(8):
            for j in range(8):
                b=tk.Button(f, width=5, height=2, font=("Arial",16),
                            command=lambda x=i,y=j: self.on_click(x,y))
                b.grid(row=i,column=j)
                self.buttons[i][j]=b

        self.status=tk.Label(root,text="", font=("Arial",14))
        self.status.pack(pady=4)
        self.update_ui()
        if self.ai_player==BLACK: self.root.after(200,self.start_ai_if_needed)

    def on_click(self,x,y):
        if self.ai_thinking: return
        if self.turn==self.ai_player: return
        moves = valid_moves(self.board, self.turn)
        if (x,y) not in moves: return
        self.board = apply_move(self.board, (x,y), self.turn)
        self.turn = -self.turn
        self.update_ui()
        self.root.after(100, self.start_ai_if_needed)

    def update_ui(self):
        w = sum(1 for r in self.board for c in r if c==WHITE)
        b = sum(1 for r in self.board for c in r if c==BLACK)
        self.status.config(text=f"Turn: {'WHITE' if self.turn==WHITE else 'BLACK'}    White:{w}  Black:{b}")
        for i in range(8):
            for j in range(8):
                c=self.board[i][j]
                btn=self.buttons[i][j]
                if c==WHITE: btn.config(text="●", fg="black", state=tk.DISABLED)
                elif c==BLACK: btn.config(text="○", fg="black", state=tk.DISABLED)
                else: btn.config(text="", state=tk.NORMAL)
        if game_over(self.board):
            winner = "Draw"
            if w>b: winner="WHITE"
            elif b>w: winner="BLACK"
            messagebox.showinfo("Game Over", f"WHITE:{w}  BLACK:{b}\nWinner: {winner}")
            for i in range(8):
                for j in range(8): self.buttons[i][j].config(state=tk.DISABLED)

    def start_ai_if_needed(self):
        if self.ai_thinking: return
        if self.turn!=self.ai_player: return
        moves = valid_moves(self.board, self.ai_player)
        if not moves:
            self.turn = -self.turn
            self.update_ui()
            return
        self.ai_thinking=True
        threading.Thread(target=self._ai_thread, daemon=True).start()

    def _ai_thread(self):
        board_copy=[r[:] for r in self.board]
        score, move = minimax_ab(board_copy, self.ai_depth, -1e9, 1e9, True, self.ai_player)
        time.sleep(0.05)
        if move:
            self.board = apply_move(self.board, move, self.ai_player)
        self.turn = -self.ai_player
        self.ai_thinking=False
        self.root.after(1, self.update_ui)

if __name__=="__main__":
    root=tk.Tk(); app=SimpleOthello(root); root.mainloop()
