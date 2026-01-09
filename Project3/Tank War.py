from cmu_graphics import *
from PIL import Image
import random
import math

class Tank:
    def __init__(self, x, y, tankLength, tankWidth):
        self.power = None
        self.pointsGained = 0
        self.x = x
        self.y = y
        self.length = tankLength
        self.width = tankWidth
        self.rotate = 0
        self.bullets = []
        self.theta = math.atan((self.width/2)/(self.length/2))
        self.halfTankDiagonal = (self.width**2+self.length**2)**0.5/2
        self.ableToShoot = True
        self.aim = False
        self.shootLaser = False
        self.numBullets = 5
        self.movable = True
        self.freezeTime = None
    
    def getUpLeft(self):
        return (self.x-self.halfTankDiagonal*math.cos(self.theta+math.radians(self.rotate)),
                self.y-self.halfTankDiagonal*math.sin(self.theta+math.radians(self.rotate)))
    
    def getUpRight(self):
        return (self.x+self.halfTankDiagonal*math.cos(self.theta-math.radians(self.rotate)),
                self.y-self.halfTankDiagonal*math.sin(self.theta-math.radians(self.rotate)))
    
    def getDownLeft(self):
        return (self.x-self.halfTankDiagonal*math.cos(self.theta-math.radians(self.rotate)),
                self.y+self.halfTankDiagonal*math.sin(self.theta-math.radians(self.rotate)))
    
    def getDownRight(self):
        return (self.x+self.halfTankDiagonal*math.cos(self.theta+math.radians(self.rotate)),
                self.y+self.halfTankDiagonal*math.sin(self.theta+math.radians(self.rotate)))
    
    def checkForwardRightRim(self, app):
        for i in app.mazeHorizontalList:
            if app.rows <= i < app.rows*(app.rows+1):
                row = i // (app.rows)
                col = i % (app.rows)
                leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                le = 0.5*self.length*math.cos(math.radians(self.rotate))
                if self.getUpRight()[1] <top<self.getDownRight()[1] and  (le+3> leftLeft-self.x>le or 8>self.x-leftLeft>=0):
                    return False
        return True
                
    def checkForwardLeftRim(self, app):
        for i in app.mazeHorizontalList:
            if app.rows <= i < app.rows*(app.rows+1):
                row = i // (app.rows)
                col = i % (app.rows)
                leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                rightLeft = leftLeft + app.pieceWidth
                if self.getUpRight()[1] >top>self.getDownRight()[1] and 0.5*self.length < self.x-rightLeft < 0.5*self.length+3:
                    return False
        return True
    
    def checkBackwardRightRim(self, app):
        for i in app.mazeHorizontalList:
            if app.rows <= i < app.rows*(app.rows+1):
                row = i // (app.rows)
                col = i % (app.rows)
                leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                if self.getDownLeft()[1] <top<self.getUpLeft()[1] and  0.5*self.length+3> leftLeft-self.x > 0.5*self.length:
                    return False
        return True

    def checkBackwardLeftRim(self, app):
        for i in app.mazeHorizontalList:
            if app.rows <= i < app.rows*(app.rows+1):
                row = i // (app.rows)
                col = i % (app.rows)
                leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                rightLeft = leftLeft + app.pieceWidth
                if self.getUpLeft()[1] <top<self.getDownLeft()[1] and 0.5*self.length < self.x-rightLeft < 0.5*self.length+3:
                    return False
        return True
    
    def checkForwardUpRim(self, app):
        for i in app.mazeVerticalList:
            if (i-app.rows) % (app.rows + 1) != 0:
                row = i // (app.rows+1)
                col = i % (app.rows+1)
                left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                downTop = upTop + app.pieceWidth
                le = 0.5*self.length*-math.sin(math.radians(self.rotate))
                if self.getUpRight()[0]<left<self.getDownRight()[0] and (le+3>self.y-downTop>le or 8>downTop-self.y>=0):
                    return False
        return True

    def checkForwardDownRim(self, app):
        for i in app.mazeVerticalList:
            if (i-app.rows) % (app.rows + 1) != 0:
                row = i // (app.rows+1)
                col = i % (app.rows+1)
                left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                le = 0.5*self.length*math.sin(math.radians(self.rotate))
                if self.getUpRight()[0]>left>self.getDownRight()[0] and (le+3>upTop-self.y>le or 8>self.y-upTop>=0):
                    return False
        return True

    def checkBackwardUpRim(self, app):
        for i in app.mazeVerticalList:
            if (i-app.rows) % (app.rows + 1) != 0:
                row = i // (app.rows+1)
                col = i % (app.rows+1)
                left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                downTop = upTop + app.pieceWidth
                le = 0.5*self.length*math.sin(math.radians(self.rotate))
                if self.getDownLeft()[0]<left<self.getUpLeft()[0] and (le+3>self.y-downTop>le or 8>downTop-self.y>=0):
                    return False
        return True

    def checkBackwardDownRim(self, app):
        for i in app.mazeVerticalList:
            if (i-app.rows) % (app.rows + 1) != 0:
                row = i // (app.rows+1)
                col = i % (app.rows+1)
                left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                le = 0.5*self.length*-math.sin(math.radians(self.rotate))
                if self.getDownLeft()[0]>left>self.getUpLeft()[0] and (le+3>upTop-self.y>le or 8>self.y-upTop>=0):
                    return False
        return True
    
    def checkInside(self, x, y):
        if distance(self.x, self.y, x, y)<=2/5*self.length + 2.5:
            return True
        return False
    
    def reset(self, resetX, resetY):
        self.x = resetX
        self.y = resetY
        self.rotate = 0
        self.bullets = []
        self.numBullets = 5
        self.length = 50
        self.width = 35
        self.aim =  False
        self.shoorLaser = False
        self.power = None

    def checkLaserPass(self, x, y): 
        return ((self.getUpLeft()[0]<x<self.getUpRight()[0] or self.getDownLeft()[0]<x<self.getDownRight()[0] or
                self.getUpLeft()[0]>x>self.getUpRight()[0] or self.getDownLeft()[0]>x>self.getDownRight()[0] or 
                self.getUpRight()[0]<x<self.getDownRight()[0] or self.getUpLeft()[0]<x<self.getDownLeft()[0] or 
                self.getUpRight()[0]>x>self.getDownRight()[0] or self.getUpLeft()[0]>x>self.getDownLeft()[0]) and 
                (self.getUpLeft()[1]<y<self.getDownLeft()[1] or self.getUpRight()[1]<y<self.getDownRight()[1] or 
                self.getUpLeft()[1]>y>self.getDownLeft()[1] or self.getUpRight()[1]>y>self.getDownRight()[1] or 
                self.getUpLeft()[1]<y<self.getUpRight()[1] or self.getDownLeft()[1]<y<self.getDownRight()[1] or 
                self.getUpLeft()[1]>y>self.getUpRight()[1] or self.getDownLeft()[1]>y>self.getDownRight()[1]))
    

tank1 = Tank(100, 100, 50, 35)
tank2 = Tank(800, 800, 50, 35)



class Bullet:
    def __init__(self, color, cx, cy, dx, dy, app):
        self.color = color
        self.cx = cx
        self.cy = cy
        self.dx = dx
        self.dy = dy
        self.time = app.counter

    def bulletBouncing(self, app):
        self.bounceVertically(app)
        self.bounceHorizontally(app)

    def bounceHorizontally(self, app):
        self.cx += self.dx
        if not self.bulletAbleToMoveRight(app) or not self.bulletAbleToMoveLeft(app):
            self.dx = -self.dx

    def bounceVertically(self, app):
        self.cy -= self.dy
        if not self.bulletAbleToMoveUp(app) or not self.bulletAbleToMoveDown(app):
            self.dy = -self.dy

    def bulletAbleToMoveUp(self, app):
        for j in app.mazeHorizontalList:
            if j < app.rows**2:
                row = j // (app.rows)
                col = j % (app.rows)
                leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                rightLeft = leftLeft + app.pieceWidth
                if 5<self.cy-top<9 and leftLeft-5 <= self.cx <= rightLeft+5:
                    return False
        for j in app.mazeVerticalList:
            if j % (app.rows + 1) != 0:
                row = j // (app.rows+1)
                col = j % (app.rows+1)
                left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                downTop = upTop + app.pieceWidth
                if self.cx-7 < left < self.cx+7 and 0<self.cy-downTop<5:
                    return False
        return True

    def bulletAbleToMoveDown(self, app):
        for j in app.mazeHorizontalList:
            if app.rows <= j < app.rows*(app.rows+1):
                row = j // (app.rows)
                col = j % (app.rows)
                leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                rightLeft = leftLeft + app.pieceWidth
                if 5<top-self.cy<9 and leftLeft-5 <= self.cx <= rightLeft+5:
                    return False
        for j in app.mazeVerticalList:
            if j % (app.rows + 1) != 0:
                row = j // (app.rows+1)
                col = j % (app.rows+1)
                left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                if self.cx-7 < left < self.cx+7 and 0<upTop-self.cy<5:
                    return False
        return True
        
    
    def bulletAbleToMoveRight(self, app):
        for i in app.mazeVerticalList:
            if i % (app.rows + 1) != 0:
                row = i // (app.rows+1)
                col = i % (app.rows+1)
                left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                downTop = upTop + app.pieceWidth
                if 5<left-self.cx<9 and upTop-5 <= self.cy <= downTop+5:
                    return False
        for i in app.mazeHorizontalList:
            if app.rows <= i < app.rows*(app.rows+1):
                row = i // (app.rows)
                col = i % (app.rows)
                leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                if self.cy-7 < top < self.cy+7 and 0<leftLeft-self.cx<5:
                    return False
        return True
        
    def bulletAbleToMoveLeft(self, app):
        for i in app.mazeVerticalList:
            if (i-app.rows) % (app.rows + 1) != 0:
                row = i // (app.rows+1)
                col = i % (app.rows+1)
                left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                downTop = upTop + app.pieceWidth
                if 5<self.cx-left<9 and upTop-5 <= self.cy <= downTop+5:
                    return False
        for i in app.mazeHorizontalList:
            if app.rows <= i < app.rows*(app.rows+1):
                row = i // (app.rows)
                col = i % (app.rows)
                leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
                rightLeft = leftLeft + app.pieceWidth
                if self.cy-5 < top < self.cy+5 and 0<self.cx-rightLeft<5:
                    return False
        return True
    

class Power:
    def __init__(self, app):
        self.powerX = None
        self.powerY = None
        self.powerType = None
    
    def resetPowerPosition(self, app):
        self.powerX = app.mazeLeft+random.randint(0, app.rows-1)*app.pieceWidth+0.5*app.pieceWidth
        self.powerY = app.mazeTop+random.randint(0, app.rows-1)*app.pieceWidth+0.5*app.pieceWidth

    def getPower(self):
        L = ['freeze','laser','strongBullet','moreBullets', 'shield']
        self.powerType = L[random.randint(0, len(L)-1)]

p = Power(app)

def importImage(name, size):
    image = Image.open(name)
    image = image.resize(size)
    image = CMUImage(image)
    return image

def onAppStart(app):
    app.height = 900
    app.width = 900
    app.rows = random.randint(3, 5)
    app.mazeLeft = 50
    app.mazeTop = 50
    app.mazeWidth = 800
    app.pieceWidth = app.mazeWidth//app.rows
    app.mazeHorizontalList = list(range(app.rows*(app.rows+1)))
    app.mazeVerticalList = list(range(app.rows*(app.rows+1)))
    maze(app)
    app.gameEnd = False
    app.gameStart = False
    app.stepsPerSecond = 50
    app.pause = True
    app.counter = 0
    app.gameOver = False
    app.generate = 'gray'


    app.imageUI = importImage("UI.png", (600, 400))#https://construct-static.com/uploads/173/c253ad68-f573-4c4d-b439-f44941aaac5b/c/-895885962/mainimage.png
    app.imageBG = importImage('BG.jpg', (800,800))#https://cdn.vectorstock.com/i/1000x1000/33/92/desert-ruins-game-background-vector-42783392.webp
    app.imageT1 = importImage('T1.png', (tank1.length, tank1.width))#https://t4.ftcdn.net/jpg/04/84/30/15/240_F_484301597_7DZqdCjHyM3k7bYYg6Rh0wAYOUGCHJRr.jpg
    app.imageT2 = importImage('T2.png', (tank2.length, tank2.width))#https://as1.ftcdn.net/v2/jpg/04/84/30/16/1000_F_484301605_l8x99s7uqY8D5N1h7ydt7a7ZSqqP1kcp.jpg
    app.imagePower = importImage('power.png', (30, 30))#https://academy.cs.cmu.edu/favicons/android-chrome-384x384.png
    app.imageShield = importImage('shield.png', (tank1.length, tank1.length))#https://cdn4.iconfinder.com/data/icons/game-ui-2-flat-filled-line/64/shield_defense_security_game_safety_protection-1024.png
    app.imageIce = importImage('ice.png', (60, 60))#https://previews.123rf.com/images/antonlunkov/antonlunkov1807/antonlunkov180700175/104378004-single-ice-cube-isolated-on-a-white-background-vector-cartoon-close-up-illustration.jpg
    app.imagePlay = importImage('play.png', (320, 100))#https://cdn.vectorstock.com/i/preview-1x/88/45/button-for-starting-game-clicking-play-vector-44158845.jpg
    app.imageRestart = importImage('restart.png', (200, 200))#https://static.thenounproject.com/png/901841-200.png
    app.imageBG2 = importImage('BG2.jpg', (900, 900))#https://cdn.vectorstock.com/i/1000x1000/33/92/desert-ruins-game-background-vector-42783392.webp

def redrawAll(app):
    if app.gameStart != True:
        drawImage(app.imageBG2,app.width/2,app.height/2, align = 'center')
        for i in app.mazeVerticalList:
            row = i // (app.rows+1)
            col = i % (app.rows+1)
            upLeft, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
            downLeft, downTop = upLeft, upTop + app.pieceWidth
            drawLine(upLeft, upTop, downLeft, downTop, fill = 'black', lineWidth = 5, opacity = 50)
        for j in app.mazeHorizontalList:
            row = j // app.rows
            col = j % app.rows
            leftLeft, leftTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
            rightLeft, rightTop = leftLeft + app.pieceWidth, leftTop
            drawLine(leftLeft, leftTop, rightLeft, rightTop, fill = 'black', lineWidth = 5, opacity = 50)
        drawLabel('TANK112!', app.width/2, app.height/4, size = 150, align = 'center', fill = 'black', border = 'Blue')
        drawImage(app.imageUI,app.width/2,app.height/2, align = 'center')
        drawImage(app.imagePlay, app.width/2, app.height-150, align = 'center')

    elif not app.gameOver:
        drawImage(app.imageBG, app.width/2,app.height/2, align = 'center')
        for i in app.mazeVerticalList:
            row = i // (app.rows+1)
            col = i % (app.rows+1)
            upLeft, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
            downLeft, downTop = upLeft, upTop + app.pieceWidth
            drawLine(upLeft, upTop, downLeft, downTop, fill = 'black', lineWidth = 5)
        for j in app.mazeHorizontalList:
            row = j // app.rows
            col = j % app.rows
            leftLeft, leftTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
            rightLeft, rightTop = leftLeft + app.pieceWidth, leftTop
            drawLine(leftLeft, leftTop, rightLeft, rightTop, fill = 'black', lineWidth = 5)


        if tank1.bullets != [] and tank1.power != 'laser':
            for bu in tank1.bullets:
                drawCircle(bu.cx, bu.cy, 5, fill = bu.color)
                if tank1.checkInside(bu.cx, bu.cy):
                    tank1.reset(100, 100)
                    break
                if tank2.checkInside(bu.cx, bu.cy):
                    if tank2.power == 'shield':
                        tank1.bullets.remove(bu)
                        tank2.power = None
                        break
                    else:
                        if bu.color == 'red':
                            tank1.pointsGained += 2
                        else:
                            tank1.pointsGained += 1
                    tank2.reset(800, 800)
                    tank1.reset(100, 100)
                    p.resetPowerPosition(app)
                    break
        
        if  tank1.power == 'laser':
            endX = tank1.x+100*(tank1.length)*math.cos(math.radians(tank1.rotate))
            endY = tank1.y+100*(tank1.length)*math.sin(math.radians(tank1.rotate))
            if tank1.aim == True:
                drawLine(tank1.x, tank1.y, endX, endY, fill = 'red')
            if tank1.shootLaser:
                x = tank1.x
                y = tank1.y
                while x < abs(endX) or y < abs(endY):
                    if tank2.checkLaserPass(x, y):
                        tank1.pointsGained += 1
                        tank2.reset(800, 800)
                        tank1.reset(100, 100)
                        tank1.power = None
                        tank1.aim = False
                        break
                    x+= 2*math.cos(math.radians(tank1.rotate))
                    y+= 2*math.sin(math.radians(tank1.rotate))
                tank1.shootLaser = False
                tank1.aim = False
                tank1.power = None

        if tank2.bullets != [] and tank2.power != 'laser':
            for bu in tank2.bullets:
                drawCircle(bu.cx, bu.cy, 5, fill = bu.color)
                if tank2.checkInside(bu.cx, bu.cy):
                    tank2.reset(800, 800)
                    break
                if tank1.checkInside(bu.cx, bu.cy):
                    if tank1.power == 'shield':
                        tank2.bullets.remove(bu)
                        tank1.power = None
                        break
                    else:
                        if bu.color == 'red':
                            tank2.pointsGained += 2
                        else:
                            tank2.pointsGained += 1
                    tank1.reset(100, 100)
                    tank2.reset(800, 800)
                    p.resetPowerPosition(app)
                    break
                

        if  tank2.power == 'laser':
            endX = tank2.x-100*(tank2.length+3)*math.cos(math.radians(tank2.rotate))
            endY = tank2.y-100*(tank2.length+3)*math.sin(math.radians(tank2.rotate))
            if tank2.aim == True:
                drawLine(tank2.x, tank2.y, endX, endY, fill = 'red')
            if tank2.shootLaser:
                x = tank2.x
                y = tank2.y
                while x > -abs(endX) or y > -abs(endY):
                    if tank1.checkLaserPass(x, y):
                        tank2.pointsGained += 1
                        tank2.reset(800, 800)
                        tank1.reset(100, 100)
                        tank2.power = None
                        tank2.aim = False
                        break
                    x-= 5*math.cos(math.radians(tank2.rotate))
                    y-= 5*math.sin(math.radians(tank2.rotate))
                tank2.shootLaser = False
                tank2.aim = False
                tank2.power = None

        if p.powerX != None:
            drawImage(app.imagePower, p.powerX, p.powerY, align = 'center')
            if tank1.checkInside(p.powerX, p.powerY):
                p.getPower()
                tank1.power = p.powerType
                if tank1.power == 'laser':
                    tank1.shootLaser = False
                    tank1.aim = True
                if tank1.power == 'moreBullets':
                    tank1.numBullets = 10
                if tank1.power == 'freeze':
                    tank1.numBullets = 5
                    tank2.movable = False
                    tank2.freezeTime = app.counter
                if tank1.power == 'shield':
                    tank1.numBullets = 5
                p.resetPowerPosition(app)
            if tank2.checkInside(p.powerX, p.powerY):
                p.getPower()
                tank2.power = p.powerType
                if tank2.power == 'laser':
                    tank2.shootLaser = False
                    tank2.aim = True
                if tank2.power == 'moreBullets':
                    tank2.numBullets = 10
                if tank2.power == 'freeze':
                    tank2.numBullets = 5
                    tank1.movable = False
                    tank1.freezeTime = app.counter
                if tank2.power == 'shield':
                    tank2.numBullets = 5
                p.resetPowerPosition(app)

        
        drawImage(app.imageT1, tank1.x, tank1.y, align = 'center', rotateAngle = tank1.rotate)
        drawImage(app.imageT2, tank2.x, tank2.y, align = 'center', rotateAngle = tank2.rotate)
        if tank1.power == 'shield':
            drawImage(app.imageShield, tank1.x, tank1.y, rotateAngle = tank1.rotate, opacity = 50, align = 'center')
        if tank2.power == 'freeze':
            drawImage(app.imageIce, tank1.x, tank1.y, align = 'center', opacity = 50)
        if tank2.power == 'shield':
            drawImage(app.imageShield, tank2.x, tank2.y, rotateAngle = tank2.rotate, opacity = 50, align = 'center')
        if tank1.power == 'freeze':
            drawImage(app.imageIce, tank2.x, tank2.y, align = 'center', opacity = 50)
        drawLabel(f'player1 : {tank1.pointsGained}', 75, 25, align = 'center', size = 20, fill = 'black')
        drawLabel(f'player2 : {tank2.pointsGained}', 210, 25, align = 'center', size = 20, fill = 'black')
        drawLabel(f'player1 power : {tank1.power}', 50, 875, align = 'left', size = 20, fill = 'black')
        drawLabel(f'player2 power : {tank2.power}', 350, 875, align = 'left', size = 20, fill = 'black')
        drawLabel(f'round : {tank1.pointsGained + tank2.pointsGained + 1}', 680, 875, align = 'center', size = 20)
        drawRect(550, 25, 150, 35, fill = app.regenerate, align = 'center')
        drawLabel(f'New maze', 550, 25, align = 'center', size = 20, fill = 'blue')

    else:
        drawImage(app.imageBG2,app.width/2,app.height/2, align = 'center')
        drawImage(app.imageUI, 450, 250, align = 'center')
        drawLabel(f'Game Over!', app.width/2,app.height/2+60, align = 'center', fill = 'black', border = 'blue', size = 100)
        if tank1.pointsGained == 3:
            winner = 'player1'
        if tank2.pointsGained == 3:
            winner = 'player2'
        drawLabel(f'winner : {winner}', app.width/2, app.height/2+150, size = 50, align = 'center', fill = 'black', border = 'blue')
        drawImage(app.imageRestart, app.width/2, app.height-150, align = 'center')
        
        

def onKeyPress(app, key):
    if key == 'space' and tank1.movable == True:
        if tank1.power != 'laser' and tank1.power != 'strongBullet' and tank1.ableToShoot:
            if len(tank1.bullets) < tank1.numBullets:
                tank1.bullets.append(Bullet('black', tank1.x+0.5*(tank1.length+3)*math.cos(math.radians(tank1.rotate)), 
                                            tank1.y+0.5*(tank1.length+3)*math.sin(math.radians(tank1.rotate)), 
                                            3.5*math.cos(math.radians(tank1.rotate)), 
                                            -3.5*math.sin(math.radians(tank1.rotate)), app))
        if tank1.power == 'laser':
            tank1.numBullets = 5
            tank1.shootLaser = True

        if tank1.power == 'strongBullet':
            tank1.numBullets = 5
            tank1.bullets.append(Bullet('red', tank1.x+0.5*(tank1.length+3)*math.cos(math.radians(tank1.rotate)), 
                                            tank1.y+0.5*(tank1.length+3)*math.sin(math.radians(tank1.rotate)), 
                                            3.5*math.cos(math.radians(tank1.rotate)), 
                                            -3.5*math.sin(math.radians(tank1.rotate)), app))
            tank1.power = None

    if key == '5' and tank2.movable == True:
        if tank2.power != 'laser' and tank2.power != 'strongBullet' and tank2.ableToShoot:
            if len(tank2.bullets) < tank2.numBullets:
                tank2.bullets.append(Bullet('black', tank2.x-0.5*(tank2.length+3)*math.cos(math.radians(tank2.rotate)),
                                            tank2.y-0.5*(tank2.length+3)*math.sin(math.radians(tank2.rotate)),
                                            -3.5*math.cos(math.radians(tank2.rotate)), 
                                            3.5*math.sin(math.radians(tank2.rotate)), app))
        if tank2.power == 'laser':
            tank2.numBullets = 5
            tank2.shootLaser = True

        if tank2.power == 'strongBullet':
            tank2.numBullets = 5
            tank2.bullets.append(Bullet('red', tank2.x-0.5*(tank2.length+3)*math.cos(math.radians(tank2.rotate)),
                                            tank2.y-0.5*(tank2.length+3)*math.sin(math.radians(tank2.rotate)),
                                            -3.5*math.cos(math.radians(tank2.rotate)), 
                                            3.5*math.sin(math.radians(tank2.rotate)), app))
            tank2.power = None


        

def onStep(app):
    app.counter += 1
    if app.gameStart != True and app.counter % (app.stepsPerSecond//5) == 0:
        app.mazeHorizontalList = list(range(app.rows*(app.rows+1)))
        app.mazeVerticalList = list(range(app.rows*(app.rows+1)))
        maze(app)
    if tank1.movable == False:
        if app.counter - tank1.freezeTime >= 2*app.stepsPerSecond:
            tank1.movable = True
            tank2.power = None
    if tank2.movable == False:
        if app.counter - tank2.freezeTime >= 2*app.stepsPerSecond:
            tank2.movable = True
            tank1.power = None
    if tank1.pointsGained >= 3 or tank2.pointsGained >= 3:
        app.gameOver = True
    for bu in tank1.bullets:
        bu.bulletBouncing(app)
    for bu in tank2.bullets:
        bu.bulletBouncing(app)
    for i in range(len(tank1.bullets)):
        if app.counter - tank1.bullets[0].time == 5*app.stepsPerSecond:
            tank1.bullets.pop(0)
    for j in range(len(tank2.bullets)):
        if app.counter - tank2.bullets[0].time == 5*app.stepsPerSecond:
            tank2.bullets.pop(0)
    

def onMousePress(app, mouseX, mouseY):
    if app.width/2-120<mouseX<app.width/2+160 and app.height-200<mouseY<app.height-100 and app.gameStart == False:
        app.gameStart = not app.gameStart
        app.mazeHorizontalList = list(range(app.rows*(app.rows+1)))
        app.mazeVerticalList = list(range(app.rows*(app.rows+1)))
        maze(app)
    if app.gameOver:
        if distance(mouseX, mouseY, app.width/2, app.height-150) <= 100:
            app.gameOver = False
            tank1.pointsGained = 0
            tank2.pointsGained = 0
            app.mazeHorizontalList = list(range(app.rows*(app.rows+1)))
            app.mazeVerticalList = list(range(app.rows*(app.rows+1)))
            maze(app)
    if not app.gameOver:
        if 475<mouseX<625 and 7.5<mouseY<42.5:
            app.mazeHorizontalList = list(range(app.rows*(app.rows+1)))
            app.mazeVerticalList = list(range(app.rows*(app.rows+1)))
            maze(app)
    


def onMouseMove(app, mouseX, mouseY):
    if not app.gameOver:
        if 475<mouseX<625 and 7.5<mouseY<42.5:
            app.regenerate = 'white'
        else:
            app.regenerate = 'gray'


def onKeyHold(app, keys):
    checkEdges1 = 0
    for point in {tank1.getUpRight(), tank1.getUpLeft(), tank1.getDownRight(), tank1.getDownLeft()}:
        if (ableToMoveUp(app, point[0], point[1]) and
        ableToMoveDown(app, point[0], point[1]) and 
        ableToMoveRight(app, point[0], point[1]) and
        ableToMoveLeft(app, point[0], point[1])):
            checkEdges1 += 1
    if checkEdges1 == 4 and tank1.movable:
        tank1.ableToShoot = True        
        if 'up' in keys:
            tank1.rotate -= 3
        if 'down' in keys:
            tank1.rotate += 3
    else:
        tank1.ableToShoot = False
    checkRightRim1 = 0
    for point in [tank1.getUpRight(), tank1.getDownRight()]:
        if (ableToMoveUp(app, point[0], point[1]) and
            ableToMoveDown(app, point[0], point[1]) and 
            ableToMoveRight(app, point[0], point[1]) and
            ableToMoveLeft(app, point[0], point[1])):
            checkRightRim1 += 1
    if (checkRightRim1 == 2 and tank1.checkForwardLeftRim(app) and tank1.checkForwardRightRim(app) and
        tank1.checkForwardUpRim(app) and tank1.checkForwardDownRim(app)):
        if 'right' in keys and tank1.movable:
            tank1.x += 3*math.cos(math.radians(tank1.rotate))
            tank1.y += 3*math.sin(math.radians(tank1.rotate))
    checkLeftRim1 = 0
    for point in [tank1.getUpLeft(), tank1.getDownLeft()]:
        if (ableToMoveUp(app, point[0], point[1]) and
            ableToMoveDown(app, point[0], point[1]) and 
            ableToMoveRight(app, point[0], point[1]) and
            ableToMoveLeft(app, point[0], point[1])):
            checkLeftRim1 += 1
    if (checkLeftRim1 == 2 and tank1.checkBackwardLeftRim(app) and tank1.checkBackwardRightRim(app) and 
        tank1.checkBackwardUpRim(app) and tank1.checkBackwardDownRim(app)):
        if 'left' in keys and tank1.movable:
            tank1.x -= 3*math.cos(math.radians(tank1.rotate))
            tank1.y -= 3*math.sin(math.radians(tank1.rotate))
    
    checkEdges2 = 0
    for point in {tank2.getUpRight(), tank2.getUpLeft(), tank2.getDownRight(), tank2.getDownLeft()}:
        if (ableToMoveUp(app, point[0], point[1]) and
        ableToMoveDown(app, point[0], point[1]) and 
        ableToMoveRight(app, point[0], point[1]) and
        ableToMoveLeft(app, point[0], point[1])):
            checkEdges2 += 1
    if checkEdges2 == 4 and tank2.movable:
        tank2.ableToShoot = True        
        if '2' in keys:
            tank2.rotate -= 3
        if '3' in keys:
            tank2.rotate += 3
    else:
        tank2.ableToShoot = False
    
    checkRightRim2 = 0
    for point in [tank2.getUpRight(), tank2.getDownRight()]:
        if (ableToMoveUp(app, point[0], point[1]) and
            ableToMoveDown(app, point[0], point[1]) and 
            ableToMoveRight(app, point[0], point[1]) and
            ableToMoveLeft(app, point[0], point[1])):
            checkRightRim2 += 1
    if (checkRightRim2 == 2 and tank2.checkForwardLeftRim(app) and tank2.checkForwardRightRim(app) and
        tank2.checkForwardUpRim(app) and tank2.checkForwardDownRim(app)):
        if '4' in keys and tank2.movable:
            tank2.x += 3*math.cos(math.radians(tank2.rotate))
            tank2.y += 3*math.sin(math.radians(tank2.rotate))

    checkLeftRim2 = 0
    for point in [tank2.getUpLeft(), tank2.getDownLeft()]:
        if (ableToMoveUp(app, point[0], point[1]) and
            ableToMoveDown(app, point[0], point[1]) and 
            ableToMoveRight(app, point[0], point[1]) and
            ableToMoveLeft(app, point[0], point[1])):
            checkLeftRim2 += 1
    if (checkLeftRim2 == 2 and tank2.checkBackwardLeftRim(app) and tank2.checkBackwardRightRim(app) and 
        tank2.checkBackwardUpRim(app) and tank2.checkBackwardDownRim(app)):
        if '1' in keys and tank2.movable:
            tank2.x -= 3*math.cos(math.radians(tank2.rotate))
            tank2.y -= 3*math.sin(math.radians(tank2.rotate))
    
    
def ableToMoveDown(app, x, y):
    for j in app.mazeHorizontalList:
        if app.rows <= j < app.rows*(app.rows+1):
            row = j // (app.rows)
            col = j % (app.rows)
            leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
            rightLeft = leftLeft + app.pieceWidth
            if abs(top-y) < 2 and leftLeft <= x <= rightLeft:
                return False
    return True
        
        
def ableToMoveRight(app, x, y):
    for i in app.mazeVerticalList:
        if i % (app.rows + 1) != 0:
            row = i // (app.rows+1)
            col = i % (app.rows+1)
            left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
            downTop = upTop + app.pieceWidth
            if abs(left-x) < 2 and upTop <= y <= downTop:
                return False
    return True
            
def ableToMoveLeft(app, x, y): 
    for i in app.mazeVerticalList:
        if (i-app.rows) % (app.rows + 1) != 0:
            row = i // (app.rows+1)
            col = i % (app.rows+1)
            left, upTop = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
            downTop = upTop + app.pieceWidth
            if abs(left-x) < 2 and upTop <= y <= downTop:
                return False
    return True

def ableToMoveUp(app, x, y):
    for j in app.mazeHorizontalList:
        if j < app.rows**2:
            row = j // (app.rows)
            col = j % (app.rows)
            leftLeft, top = app.mazeLeft + col*app.pieceWidth, app.mazeTop + row*app.pieceWidth
            rightLeft = leftLeft + app.pieceWidth
            if abs(top - y) < 2 and leftLeft <= x <= rightLeft:
                return False
    return True

def distance(x1, y1, x2, y2):
    return ((x1-x2)**2+(y1-y2)**2)**0.5

def maze(app):
    generateMaze(app, random.randint(1,app.rows**2), set())

def generateMaze(app, location, visited):
    if len(visited) > app.rows * app.rows:
        return True
    else:
        L = [1, 2, 3, 4]
        for k in range(len(L)):
            direction = L[random.randint(0, len(L)-1)]
            L.remove(direction)
            if direction == 1:
                visited.add(location)
                if check(app, location, direction, visited) and app.mazeHorizontalList.count(location-1) == 1:
                    app.mazeHorizontalList.remove(location-1)
                    solution = generateMaze(app, location-app.rows, visited)
                    if solution != None:
                        return solution
            if direction == 2:
                visited.add(location)
                if check(app, location, direction, visited) and app.mazeVerticalList.count(location + (location-1)//(app.rows)) == 1:
                    app.mazeVerticalList.remove(location + (location-1)//(app.rows))
                    solution = generateMaze(app, location+1, visited)
                    if solution != None:
                        return solution
            if direction == 3:
                visited.add(location)
                if check(app, location, direction, visited) and app.mazeHorizontalList.count(location+app.rows-1) == 1:
                    app.mazeHorizontalList.remove(location+app.rows-1)
                    solution = generateMaze(app, location+app.rows, visited)
                    if solution != None:
                        return solution
            if direction == 4:
                visited.add(location)
                if check(app, location, direction, visited) and app.mazeVerticalList.count(location-1+(location-1)//(app.rows)) == 1:
                    app.mazeVerticalList.remove(location-1+(location-1)//(app.rows))
                    solution = generateMaze(app, location-1, visited)
                    if solution != None:
                        return solution
        return None
    
def check(app, location, direction, visited):
    if direction == 1:
        return location-app.rows > 0 and location-app.rows not in visited
    if direction == 2:
        return location%app.rows != 0 and location+1 not in visited
    if direction == 3:
        return location+app.rows < app.rows*app.rows and location+app.rows not in visited
    if direction == 4:
        return (location-1)%app.rows != 0 and location -1 not in visited


def main():
    runApp()

main()




